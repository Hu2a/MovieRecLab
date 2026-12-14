import pytest
from moviereclab.artifacts import run_directory, sha256, write_json
from moviereclab.day09 import read_result


def test_read_result_integrity(tmp_path):
    p = run_directory(tmp_path, 'day09-test')
    p.mkdir(parents=True)
    names = ['summary.json','per-user.json','paired.json','report.csv','report.md']
    for name in names:
        (p/name).write_text('{}', encoding='utf-8')
    manifest = {'kind': 'day09_evaluation', 'status': 'success', 'run_id': 'day09-test',
                'files': {n: sha256(p/n) for n in names}}
    write_json(p/'manifest.json', manifest)
    assert read_result(tmp_path, 'day09-test')['summary'] == {}
    (p/'report.csv').write_text('tampered', encoding='utf-8')
    with pytest.raises(ValueError):
        read_result(tmp_path, 'day09-test')


def test_read_result_failed_and_path(tmp_path):
    p = run_directory(tmp_path, 'failed')
    p.mkdir(parents=True)
    write_json(p/'manifest.json', {'kind': 'day09_evaluation', 'status': 'failed'})
    with pytest.raises(ValueError):
        read_result(tmp_path, 'failed')
    with pytest.raises(ValueError):
        read_result(tmp_path, '../escape')


@pytest.mark.day09
@pytest.mark.learning
def test_batch_all_strategies():
    import pandas as pd
    from moviereclab.day09 import STRATEGIES, evaluate
    from moviereclab.recsys.contracts import RecallHit, TimeSplit
    from moviereclab.recsys.pipeline import RecallPipeline

    class Route:
        def recall(self, context, limit, as_of):
            return [RecallHit(m, 'mf', 1., i) for i, m in enumerate((10,20,30), 1)]

    class Pipeline:
        fine_limit = 80
        retrieval = RecallPipeline({s: Route() for s in ('popularity','itemcf','mf')},
                                   {10,20,30}, 200, 400)

        def run(self, context, **kwargs):
            current = kwargs['candidates']
            trace = list(kwargs['recall_stages'])
            for name, enabled in [('coarse', kwargs['coarse_enabled']),
                                  ('fine', kwargs['fine_enabled'])]:
                if enabled:
                    trace.append({'stage': name, 'candidates': [
                        {'movie_raw_id': c.movie_id} for c in current]})
            return current, trace, {}, {}, ''

    def frame(rows):
        return pd.DataFrame(rows, columns=['user_raw_id','movie_raw_id','rating','event_time_utc'])
    a = frame([(1,10,5,1),(2,20,5,2),(2,30,5,3)])
    split = TimeSplit({'A':a, 'B':a.iloc[:0], 'C':frame([(1,30,5,21)]),
                       'D':frame([(1,20,5,31)])}, (10,20,30), 'test')
    for window in ('C','D'):
        summary, rows, paired = evaluate(Pipeline(), split,
            {10:[1,0],20:[0,1],30:[1,0]}, 4, sorted(STRATEGIES), [1.,.8,.5,.2], 42, 20, window)
        assert len(summary) == len(STRATEGIES)+4
        assert rows['full'][0]['relevant_count'] == 1
        assert paired['full']['delta'] == 0
        assert summary['full']['coverage@20'] > 0
