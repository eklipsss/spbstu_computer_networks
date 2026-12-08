from __future__ import annotations

import argparse
import csv
import heapq
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import matplotlib.pyplot as plt

from lab1 import PASTEL_COLORS


EdgeKey = Tuple[int, int]


def edge_key(a: int, b: int) -> EdgeKey:
    return (a, b) if a < b else (b, a)


@dataclass(frozen=True)
class LSA:
    origin: int
    sequence: int
    links: Tuple[Tuple[int, float], ...]


@dataclass(frozen=True)
class Route:
    destination: int
    cost: float
    next_hop: Optional[int]
    path: Tuple[int, ...]


@dataclass
class DeliveryResult:
    source: int
    destination: int
    success: bool
    path: List[int] = field(default_factory=list)
    cost: float = math.inf
    reason: str = ""


class Router:

    def __init__(self, router_id: int):
        self.router_id = router_id
        self.neighbors: Dict[int, float] = {}
        self.lsdb: Dict[int, LSA] = {}
        self.routing_table: Dict[int, Route] = {}
        self._sequence = 0
        self._last_advertised_links: Optional[Tuple[Tuple[int, float], ...]] = None

    def set_neighbors(self, neighbors: Dict[int, float]) -> None:
        self.neighbors = dict(sorted(neighbors.items()))

    def originate_lsa(self, force: bool = False) -> Optional[LSA]:
        current_links = tuple(sorted(self.neighbors.items()))
        if not force and current_links == self._last_advertised_links:
            return None

        self._sequence += 1
        lsa = LSA(self.router_id, self._sequence, current_links)
        self._last_advertised_links = current_links
        self.lsdb[self.router_id] = lsa
        return lsa

    def receive_lsa(self, lsa: LSA) -> bool:
        known = self.lsdb.get(lsa.origin)
        if known is not None and known.sequence >= lsa.sequence:
            return False

        self.lsdb[lsa.origin] = lsa
        return True

    def rebuild_routing_table(self) -> None:
        graph = self._graph_from_lsdb()
        distances, previous = self._dijkstra(graph, self.router_id)
        table: Dict[int, Route] = {}

        for destination in sorted(graph):
            if destination == self.router_id or math.isinf(distances[destination]):
                continue

            path = self._restore_path(previous, destination)
            if len(path) < 2:
                continue

            table[destination] = Route(
                destination=destination,
                cost=distances[destination],
                next_hop=path[1],
                path=tuple(path),
            )

        self.routing_table = table

    def _graph_from_lsdb(self) -> Dict[int, Dict[int, float]]:
        """
        Связь учитывается при расчёте маршрутов, только если оба маршрутизатора объявили её в LSA.
        Это позволяет исключить отказавшую связь, если в базе ещё есть устаревшее объявление.
        """
        all_nodes = set(self.lsdb)
        for lsa in self.lsdb.values():
            all_nodes.update(neighbor for neighbor, _ in lsa.links)

        graph: Dict[int, Dict[int, float]] = {node: {} for node in all_nodes}
        advertised = {origin: dict(lsa.links) for origin, lsa in self.lsdb.items()}

        for a, neighbors in advertised.items():
            for b, cost_ab in neighbors.items():
                reverse = advertised.get(b, {}).get(a)
                if reverse is None:
                    continue
                cost = min(cost_ab, reverse)
                graph[a][b] = cost
                graph[b][a] = cost

        return graph

    @staticmethod
    def _dijkstra(
        graph: Dict[int, Dict[int, float]],
        source: int,
    ) -> Tuple[Dict[int, float], Dict[int, Optional[int]]]:
        distances = {node: math.inf for node in graph}
        previous: Dict[int, Optional[int]] = {node: None for node in graph}
        if source not in graph:
            graph[source] = {}
            previous[source] = None
        distances[source] = 0.0

        queue: List[Tuple[float, int]] = [(0.0, source)]
        while queue:
            distance, node = heapq.heappop(queue)
            if distance != distances[node]:
                continue

            for neighbor, weight in graph[node].items():
                candidate = distance + weight
                if candidate < distances[neighbor]:
                    distances[neighbor] = candidate
                    previous[neighbor] = node
                    heapq.heappush(queue, (candidate, neighbor))
                elif candidate == distances[neighbor]:
                    # При равной стоимости выбираем предшественника с меньшим номером.
                    previous_node = previous[neighbor]
                    if previous_node is None or node < previous_node:
                        previous[neighbor] = node
                        heapq.heappush(queue, (candidate, neighbor))

        return distances, previous

    def _restore_path(self, previous: Dict[int, Optional[int]], destination: int) -> List[int]:
        path = [destination]
        current = destination
        while current != self.router_id:
            current = previous.get(current)
            if current is None:
                return []
            path.append(current)
        path.reverse()
        return path


class OSPFNetwork:
    """
    Модель одной области OSPF, в которой каждая связь соединяет два маршрутизатора.
    """

    def __init__(self, name: str, edges: Iterable[Tuple[int, int, float]]):
        self.name = name
        edge_list = list(edges)
        node_ids: Set[int] = set()
        self.costs: Dict[EdgeKey, float] = {}

        for a, b, cost in edge_list:
            if a == b:
                raise ValueError("A link must connect two different routers")
            if cost <= 0:
                raise ValueError("OSPF link cost must be positive")
            key = edge_key(a, b)
            if key in self.costs:
                raise ValueError(f"Duplicate link {key}")
            self.costs[key] = float(cost)
            node_ids.update((a, b))

        self.routers = {node: Router(node) for node in sorted(node_ids)}
        self.active_links: Set[EdgeKey] = set(self.costs)
        self.failed_links: Set[EdgeKey] = set()
        self.lsa_transmissions = 0
        self._sync_physical_neighbors()

    def _sync_physical_neighbors(self) -> None:
        for router in self.routers.values():
            router.set_neighbors({})

        for a, b in sorted(self.active_links):
            cost = self.costs[(a, b)]
            self.routers[a].neighbors[b] = cost
            self.routers[b].neighbors[a] = cost

    def converge(self, force_initial: bool = False) -> int:
        """
        Распространяет обновлённые LSA по работающим связям и пересчитывает маршруты.
        Возвращает число передач LSA между соседними маршрутизаторами за этот раунд.
        """
        self._sync_physical_neighbors()
        queue: List[Tuple[int, int, LSA]] = []
        transmissions = 0

        for router_id, router in sorted(self.routers.items()):
            lsa = router.originate_lsa(force=force_initial)
            if lsa is None:
                continue
            for neighbor in sorted(router.neighbors):
                queue.append((router_id, neighbor, lsa))
                transmissions += 1

        cursor = 0
        while cursor < len(queue):
            sender_id, receiver_id, lsa = queue[cursor]
            cursor += 1

            receiver = self.routers[receiver_id]
            if not receiver.receive_lsa(lsa):
                continue

            for neighbor in sorted(receiver.neighbors):
                if neighbor == sender_id:
                    continue
                queue.append((receiver_id, neighbor, lsa))
                transmissions += 1

        for router in self.routers.values():
            router.rebuild_routing_table()

        self.lsa_transmissions += transmissions
        return transmissions

    def fail_links(self, links: Iterable[EdgeKey]) -> None:
        failed = {edge_key(a, b) for a, b in links}
        if not failed <= self.active_links:
            raise ValueError("Only active links can fail")

        self.active_links.difference_update(failed)
        self.failed_links.update(failed)
        self._sync_physical_neighbors()

    def fail_random_links(
        self,
        probability: float,
        rng: random.Random,
        ensure_at_least_one: bool = False,
    ) -> List[EdgeKey]:
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Failure probability must lie in [0, 1]")

        active = sorted(self.active_links)
        failed = [edge for edge in active if rng.random() < probability]
        if ensure_at_least_one and active and not failed:
            failed = [rng.choice(active)]

        self.fail_links(failed)
        return failed

    def send_data(self, source: int, destination: int) -> DeliveryResult:
        if source not in self.routers or destination not in self.routers:
            return DeliveryResult(source, destination, False, reason="неизвестный маршрутизатор")
        if source == destination:
            return DeliveryResult(source, destination, True, [source], 0.0)

        current = source
        path = [source]
        cost = 0.0
        visited: Set[int] = {source}

        while current != destination:
            route = self.routers[current].routing_table.get(destination)
            if route is None or route.next_hop is None:
                return DeliveryResult(
                    source,
                    destination,
                    False,
                    path,
                    cost,
                    f"у маршрутизатора {current} нет маршрута до узла {destination}",
                )

            next_hop = route.next_hop
            link = edge_key(current, next_hop)
            if link not in self.active_links:
                return DeliveryResult(
                    source,
                    destination,
                    False,
                    path,
                    cost,
                    f"связь {current}–{next_hop} недоступна",
                )

            cost += self.costs[link]
            current = next_hop
            path.append(current)

            if current in visited:
                return DeliveryResult(
                    source,
                    destination,
                    False,
                    path,
                    cost,
                    "обнаружена петля маршрутизации",
                )
            visited.add(current)

        return DeliveryResult(source, destination, True, path, cost)

    def route_rows(self, stage: str) -> List[dict]:
        rows: List[dict] = []

        for router_id, router in sorted(self.routers.items()):
            destinations = sorted(set(self.routers) - {router_id})
            for destination in destinations:
                route = router.routing_table.get(destination)
                rows.append(
                    {
                        "topology": self.name,
                        "stage": stage,
                        "router": router_id,
                        "destination": destination,
                        "reachable": route is not None,
                        "next_hop": "" if route is None else route.next_hop,
                        "cost": "" if route is None else route.cost,
                        "path": "" if route is None else "->".join(map(str, route.path)),
                    }
                )
        return rows


TOPOLOGIES: Dict[str, List[Tuple[int, int, float]]] = {
    "line": [
        (0, 1, 2),
        (1, 2, 1),
        (2, 3, 3),
        (3, 4, 2),
    ],
    "ring": [
        (0, 1, 2),
        (1, 2, 1),
        (2, 3, 2),
        (3, 4, 1),
        (4, 0, 3),
    ],
    "star": [
        (0, 1, 1),
        (0, 2, 2),
        (0, 3, 3),
        (0, 4, 4),
    ],
}


TOPOLOGY_NAMES = {
    "line": "Линия",
    "ring": "Кольцо",
    "star": "Звезда",
}


TEST_PAIRS = {
    "line": (0, 4),
    "ring": (0, 3),
    "star": (1, 4),
}


def positions_for(name: str, nodes: Iterable[int]) -> Dict[int, Tuple[float, float]]:
    nodes = sorted(nodes)
    if name == "line":
        return {node: (float(index), 0.0) for index, node in enumerate(nodes)}
    if name == "star":
        positions = {0: (0.0, 0.0)}
        leaves = [node for node in nodes if node != 0]
        for index, node in enumerate(leaves):
            angle = 2.0 * math.pi * index / max(1, len(leaves))
            positions[node] = (math.cos(angle), math.sin(angle))
        return positions

    positions = {}
    for index, node in enumerate(nodes):
        angle = 2.0 * math.pi * index / max(1, len(nodes)) + math.pi / 2
        positions[node] = (math.cos(angle), math.sin(angle))
    return positions


def plot_topology(network: OSPFNetwork, output: Path, title: str) -> None:
    positions = positions_for(network.name, network.routers)
    plt.figure(figsize=(8, 5))

    for index, (edge, cost) in enumerate(sorted(network.costs.items())):
        a, b = edge
        x = [positions[a][0], positions[b][0]]
        y = [positions[a][1], positions[b][1]]
        color = PASTEL_COLORS[index % (len(PASTEL_COLORS) - 1)]
        if edge in network.active_links:
            plt.plot(x, y, linewidth=2, color=color)
        else:
            plt.plot(x, y, linewidth=1.5, linestyle="--", alpha=0.55, color=color)

        mid_x = (x[0] + x[1]) / 2
        mid_y = (y[0] + y[1]) / 2
        plt.text(
            mid_x,
            mid_y,
            f"Вес {cost:g}",
            ha="center",
            va="center",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )

    for node, (x, y) in positions.items():
        plt.scatter([x], [y], s=550, color=PASTEL_COLORS[-1], zorder=3)
        plt.text(x, y, str(node), ha="center", va="center", zorder=4)

    plt.title(title)
    plt.axis("equal")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output, dpi=180, bbox_inches="tight")
    plt.close()


def save_routes(rows: List[dict], path: Path) -> None:
    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_delivery(result: DeliveryResult) -> str:
    path = " → ".join(map(str, result.path)) or "нет"
    if result.success:
        return f"маршрут {path}, стоимость {result.cost:g}"
    return f"пакет не доставлен ({result.reason}), пройденный путь {path}"


def run_scenario(
    name: str,
    failure_probability: float,
    seed: int,
    output_dir: Path,
    ensure_failure: bool,
) -> Tuple[List[dict], str]:
    network = OSPFNetwork(name, TOPOLOGIES[name])
    topology_name = TOPOLOGY_NAMES[name]
    source, destination = TEST_PAIRS[name]

    initial_lsa_tx = network.converge(force_initial=True)
    before_rows = network.route_rows("before_failure")
    before_delivery = network.send_data(source, destination)

    plot_topology(
        network,
        output_dir / f"{name}_before.png",
        f"{topology_name} до отказов связей",
    )

    rng = random.Random(seed)
    failed = network.fail_random_links(
        failure_probability,
        rng,
        ensure_at_least_one=ensure_failure,
    )
    reconvergence_lsa_tx = network.converge(force_initial=False)
    after_rows = network.route_rows("after_failure")
    after_delivery = network.send_data(source, destination)

    plot_topology(
        network,
        output_dir / f"{name}_after.png",
        f"{topology_name} после отказов связей",
    )

    failed_text = ", ".join(f"{a}–{b}" for a, b in failed) if failed else "нет"
    test_pair = f"{source} → {destination}"
    summary = (
        f"[{topology_name}]\n"
        f"Передачи LSA между соседями при начальной сходимости — {initial_lsa_tx}\n"
        f"Проверка доставки до отказов ({test_pair}) — {format_delivery(before_delivery)}\n"
        f"Отказавшие связи — {failed_text}\n"
        f"Передачи LSA между соседями при повторной сходимости — {reconvergence_lsa_tx}\n"
        f"Проверка доставки после отказов ({test_pair}) — {format_delivery(after_delivery)}\n"
    )
    return before_rows + after_rows, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Educational OSPF link-state routing simulator"
    )
    parser.add_argument(
        "--topologies",
        nargs="+",
        choices=sorted(TOPOLOGIES),
        default=["line", "ring", "star"],
        help="Topologies to simulate",
    )
    parser.add_argument(
        "--failure-probability",
        type=float,
        default=0.30,
        help="Independent probability that each physical link fails in the failure round",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=247,
        help="Base random seed",
    )
    parser.add_argument(
        "--ensure-failure",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If no link failed randomly, fail one uniformly chosen link for demonstration",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Directory for CSV, text summary and figures",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.failure_probability <= 1.0:
        raise SystemExit("--failure-probability must be between 0 and 1")

    args.output.mkdir(parents=True, exist_ok=True)
    all_rows: List[dict] = []
    summaries: List[str] = []

    for index, name in enumerate(args.topologies):
        rows, summary = run_scenario(
            name=name,
            failure_probability=args.failure_probability,
            seed=args.seed + index * 1000,
            output_dir=args.output,
            ensure_failure=args.ensure_failure,
        )
        all_rows.extend(rows)
        summaries.append(summary)
        print(summary)

    save_routes(all_rows, args.output / "routing_tables.csv")
    (args.output / "summary.txt").write_text("\n".join(summaries), encoding="utf-8")
    print(f"Результаты сохранены в {args.output.resolve()}")


if __name__ == "__main__":
    main()
