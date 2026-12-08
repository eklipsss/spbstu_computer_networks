import random
from unittest.mock import patch

from lab2 import OSPFNetwork
from lab3 import SCENARIOS, TOPOLOGIES, Scenario, choose_replicas, run_case, send_file


def test_replica_selection():
    for name, source, expected in (("line", 0, [1, 2]), ("star", 1, [0, 2])):
        network = OSPFNetwork(name, TOPOLOGIES[name])
        network.converge(force_initial=True)
        assert choose_replicas(network, source) == expected


def test_block_delivery():
    blocks = [bytes([index]) for index in range(20)]
    for protocol in ("GBN", "SR"):
        restored, stats = send_file([0, 1, 2], blocks, protocol, 5, 0.3, random.Random(42))
        assert restored == blocks
        assert stats.frames_over_links == 2 * len(blocks)
        assert stats.retransmissions > 0


def test_recovery_after_failure():
    expected_paths = {"line": "2->3->4->5", "ring": "5->4->3", "star": "0->5"}
    for name, path in expected_paths.items():
        for protocol in ("GBN", "SR"):
            result = run_case(name, protocol, 5, 0.2, 42)
            assert result["verified"]
            assert result["recovery_path"] == path


def test_unreachable_replicas():
    scenario = Scenario(source=0, client=5, failed_link=(2, 3))
    with patch.dict(SCENARIOS, {"line": scenario}):
        result = run_case("line", "SR", 5, 0.2, 42)

    assert result["replicas"] == "1;2"
    assert result["selected_replica"] == ""
    assert not result["verified"]
    assert result["recovery_attempts"] == 0


if __name__ == "__main__":
    test_replica_selection()
    test_block_delivery()
    test_recovery_after_failure()
    test_unreachable_replicas()
    print("Проверки резервного копирования и восстановления пройдены")
