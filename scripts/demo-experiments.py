"""Day09手算演示；只执行学习函数，不访问模型或数据库。"""
from moviereclab.recsys.evaluation.experiments import (
    paired_bootstrap,
    source_diagnostics,
)

if __name__ == '__main__':
    try:
        print(source_diagnostics({'itemcf': [1,2], 'mf': [2,3]}, {1,2,4}))
        print(paired_bootstrap([{'user_id': 1, 'value': .5}],
                               [{'user_id': 1, 'value': .75}]))
    except NotImplementedError as exc:
        print(f'未完成：{exc}')
        raise SystemExit(2) from None
