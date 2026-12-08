from __future__ import annotations

import argparse
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt

from lab1 import PASTEL_COLORS, run_one, save_csv
from lab2 import TOPOLOGY_NAMES, DeliveryResult, EdgeKey, OSPFNetwork


@dataclass(frozen=True)
class Scenario:
    source: int
    client: int
    failed_link: EdgeKey


@dataclass
class TransferSummary:
    attempts: int = 0
    frames_over_links: int = 0

    @property
    def retransmissions(self) -> int:
        return self.attempts - self.frames_over_links

    def add(self, transfer: TransferSummary) -> None:
        self.attempts += transfer.attempts
        self.frames_over_links += transfer.frames_over_links


TOPOLOGIES = {
    "line": [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1)],
    "ring": [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1), (5, 0, 1)],
    "star": [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1), (0, 5, 1)],
}


SCENARIOS = {
    "line": Scenario(source=0, client=5, failed_link=(1, 2)),
    "ring": Scenario(source=0, client=3, failed_link=(2, 3)),
    "star": Scenario(source=1, client=5, failed_link=(0, 2)),
}


def choose_replicas(network: OSPFNetwork, source: int, count: int = 2) -> List[int]:
    routes = network.routers[source].routing_table.values()
    nearest = sorted(routes, key=lambda route: (route.cost, route.destination))
    return [route.destination for route in nearest[:count]]


def make_file(block_count: int) -> List[bytes]:
    if block_count < 0:
        raise ValueError("block_count must be non-negative")

    block_size = 64
    size = block_count * block_size
    text = (
        "Computer networks laboratory: replicated backup over a routed network. "
        "Each replica stores the complete logical file. "
    ).encode("utf-8")
    copies = (size + len(text) - 1) // len(text)
    payload = (text * copies)[:size]
    return [payload[i:i + block_size] for i in range(0, size, block_size)]


def digest(blocks: List[bytes]) -> str:
    return hashlib.sha256(b"".join(blocks)).hexdigest()


def send_file(
    path: List[int],
    file_blocks: List[bytes],
    protocol: str,
    window_size: int,
    loss_probability: float,
    rng: random.Random,
) -> Tuple[List[bytes], TransferSummary]:
    if not path:
        raise ValueError("path must contain at least one router")

    blocks = list(file_blocks)
    stats = TransferSummary()
    if not blocks:
        return blocks, stats

    for _ in range(len(path) - 1):
        received: Dict[int, bytes] = {}

        def receive_block(seq: int) -> None:
            received[seq] = blocks[seq]

        result = run_one(
            protocol=protocol,
            packet_count=len(blocks),
            window_size=window_size,
            loss_probability=loss_probability,
            seed=rng.getrandbits(64),
            propagation_delay=20,
            timeout=50,
            on_receive=receive_block,
        )
        if len(received) != len(blocks):
            raise RuntimeError("Передача завершилась до получения всех блоков")

        blocks = [received[seq] for seq in range(len(blocks))]
        stats.attempts += result.transmissions
        stats.frames_over_links += result.packet_count

    return blocks, stats


def run_case(
    topology: str,
    protocol: str,
    win: int,
    p: float,
    seed: int,
    block_count: int = 80,
) -> dict:
    scenario = SCENARIOS[topology]
    source = scenario.source
    client = scenario.client
    failure = scenario.failed_link
    protocol = protocol.upper()
    rng = random.Random(seed)
    file_blocks = make_file(block_count)
    file_hash = digest(file_blocks)

    network = OSPFNetwork(topology, TOPOLOGIES[topology])
    network.converge(force_initial=True)
    replicas = choose_replicas(network, source)
    replica_data: Dict[int, List[bytes]] = {}
    backup_stats = TransferSummary()

    for replica in replicas:
        route = network.send_data(source, replica)
        if not route.success:
            continue
        blocks, stats = send_file(route.path, file_blocks, protocol, win, p, rng)
        if digest(blocks) != file_hash:
            raise RuntimeError(f"Копия на узле {replica} не прошла проверку SHA-256")
        replica_data[replica] = blocks
        backup_stats.add(stats)

    network.fail_links([failure])
    network.converge()

    reachable: List[DeliveryResult] = []
    for replica in replica_data:
        route = network.send_data(replica, client)
        if route.success:
            reachable.append(route)

    selected_replica = ""
    recovery_path = ""
    recovery_stats = TransferSummary()
    verified = False
    if reachable:
        route = min(reachable, key=lambda route: (route.cost, route.source))
        restored, recovery_stats = send_file(
            route.path, replica_data[route.source], protocol, win, p, rng
        )
        selected_replica = route.source
        recovery_path = "->".join(map(str, route.path))
        verified = digest(restored) == file_hash

    return {
        "topology": topology,
        "protocol": protocol,
        "window": win,
        "loss_percent": int(p * 100),
        "source": source,
        "client": client,
        "replicas": ";".join(map(str, replica_data)),
        "failed_link": f"{failure[0]}-{failure[1]}",
        "selected_replica": selected_replica,
        "recovery_path": recovery_path,
        "verified": verified,
        "backup_attempts": backup_stats.attempts,
        "backup_retransmissions": backup_stats.retransmissions,
        "recovery_attempts": recovery_stats.attempts,
        "recovery_retransmissions": recovery_stats.retransmissions,
        "control_lsa_transmissions": network.lsa_transmissions,
    }


def plot(rows: List[dict], protocol: str, output: Path) -> None:
    plt.figure(figsize=(8, 5))
    for index, topology in enumerate(TOPOLOGIES):
        selected = [r for r in rows if r["topology"] == topology and r["protocol"] == protocol]
        selected.sort(key=lambda r: r["loss_percent"])
        x = [r["loss_percent"] for r in selected]
        y = [r["mean_total_retransmissions"] for r in selected]
        plt.plot(
            x,
            y,
            marker="o",
            color=PASTEL_COLORS[index % len(PASTEL_COLORS)],
            label=TOPOLOGY_NAMES[topology],
        )

    plt.xlabel("Вероятность потери кадра, %")
    plt.ylabel("Среднее число повторных передач")
    plt.title(f"{protocol}: повторные передачи при копировании и восстановлении")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def experiment(output: Path, repeats: int) -> List[dict]:
    window_size = 5
    base_seed = 50_000
    loss_probabilities = [0.0, 0.1, 0.2, 0.3, 0.4]
    rows: List[dict] = []

    for topology_index, topology in enumerate(TOPOLOGIES):
        for protocol_index, protocol in enumerate(("GBN", "SR")):
            for loss_index, p in enumerate(loss_probabilities):
                runs: List[dict] = []
                for repeat in range(repeats):
                    seed = (
                        base_seed
                        + topology_index * 10_000_000
                        + protocol_index * 1_000_000
                        + loss_index * 10_000
                        + repeat
                    )
                    runs.append(run_case(topology, protocol, window_size, p, seed))

                rows.append(
                    {
                        "topology": topology,
                        "protocol": protocol,
                        "loss_percent": int(p * 100),
                        "mean_backup_attempts": mean(r["backup_attempts"] for r in runs),
                        "mean_recovery_attempts": mean(r["recovery_attempts"] for r in runs),
                        "mean_total_retransmissions": mean(
                            r["backup_retransmissions"] + r["recovery_retransmissions"]
                            for r in runs
                        ),
                        "verification_rate": mean(r["verified"] for r in runs),
                    }
                )

    save_csv(rows, output / "experiment.csv")
    plot(rows, "GBN", output / "gbn_retransmissions.png")
    plot(rows, "SR", output / "sr_retransmissions.png")
    return rows


def write_demo(output: Path) -> None:
    rows = [run_case(name, "SR", 5, 0.2, 2026 + index) for index, name in enumerate(TOPOLOGIES)]
    save_csv(rows, output / "demo.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Резервное копирование с репликацией в сети OSPF")
    parser.add_argument("--repeats", type=int, default=40, help="Число повторов эксперимента")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Папка для таблиц и графиков",
    )
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats должен быть положительным")
    return args


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    experiment(args.output, args.repeats)
    write_demo(args.output)
    print(f"Результаты сохранены в {args.output.resolve()}")


if __name__ == "__main__":
    main()
