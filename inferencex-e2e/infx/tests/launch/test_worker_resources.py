import re

import pytest

from infx.srt_slurm.resources import WorkerResources, worker_resources


@pytest.mark.parametrize('count,gpus', [(0, 4), (-1, 4), (True, 4), (1, 0), (1, True), (1, 1.5)])
def test_invalid_worker_requests_fail(count, gpus):
    with pytest.raises(ValueError, match='positive integer'):
        WorkerResources(count, gpus)


def test_resource_input_does_not_infer_gpus_from_engine_parallelism():
    with pytest.raises(ValueError, match='GPU_COUNT'):
        worker_resources({'IS_MULTINODE': 'false', 'TP': '4'})
    assert worker_resources({'IS_MULTINODE': 'false', 'TP': '4', 'GPU_COUNT': '16'}) == {
        'agg': WorkerResources(1, 16)
    }


def test_aggregate_multinode_request_uses_active_logical_worker_only():
    assert worker_resources({
        'IS_MULTINODE': 'true', 'DISAGG': 'false',
        'PREFILL_NUM_WORKERS': '1', 'PREFILL_GPUS_PER_WORKER': '16',
        'DECODE_NUM_WORKERS': '0', 'DECODE_GPUS_PER_WORKER': '16',
    }) == {'agg': WorkerResources(1, 16)}


@pytest.mark.parametrize('flags', [{'IS_MULTINODE': 'TRUE'}, {'IS_MULTINODE': 'true', 'DISAGG': '1'}])
def test_a_misspelled_topology_flag_fails_instead_of_choosing_a_layout(flags):
    environment = {
        'GPU_COUNT': '8', 'PREFILL_NUM_WORKERS': '1', 'PREFILL_GPUS_PER_WORKER': '8',
        'DECODE_NUM_WORKERS': '1', 'DECODE_GPUS_PER_WORKER': '8', **flags,
    }
    with pytest.raises(ValueError, match='must be true or false'):
        worker_resources(environment)


@pytest.mark.parametrize('value', [' 8 ', '1_6', '\u0668', '+8', '08', '8.0', '0'])
@pytest.mark.parametrize('name', ['GPU_COUNT', 'DECODE_GPUS_PER_WORKER'])
def test_a_count_must_be_written_as_plain_decimal_digits(name, value):
    environment = {
        'IS_MULTINODE': 'false' if name == 'GPU_COUNT' else 'true', 'DISAGG': 'true',
        'GPU_COUNT': '8', 'PREFILL_NUM_WORKERS': '1', 'PREFILL_GPUS_PER_WORKER': '8',
        'DECODE_NUM_WORKERS': '2', 'DECODE_GPUS_PER_WORKER': '8', name: value,
    }
    with pytest.raises(ValueError, match=re.escape(f'{name} must be a positive integer, got {value!r}')):
        worker_resources(environment)
