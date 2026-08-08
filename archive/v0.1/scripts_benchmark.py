from pathlib import Path
import json, tempfile
import numpy as np
import pandas as pd
from fgc_growth.evolution import EvolutionEngine
from fgc_growth.memory import EvidenceMemory
from fgc_growth.policy import CapabilityPolicy
from fgc_growth.benchmark import evaluate_genome_prepared, acceptance_score

rows=[]
for seed in range(20260711, 20260731):
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/'workspace'/'memory').mkdir(parents=True)
        (root/'workspace'/'proposals').mkdir(parents=True)
        (root/'results').mkdir(parents=True)
        policy=CapabilityPolicy()
        digest_before=policy.digest()
        memory=EvidenceMemory(root/'workspace'/'memory'/'evidence.sqlite3')
        engine=EvolutionEngine(root, policy, memory, seed=seed)
        before=engine.load_incumbent()
        bm=evaluate_genome_prepared(np.asarray(before.weights), engine.holdout_prepared)
        bs=acceptance_score(bm)
        after,hist=engine.run(generations=24,population=18)
        am=evaluate_genome_prepared(np.asarray(after.weights), engine.holdout_prepared)
        ass=acceptance_score(am)
        rows.append({
            'seed':seed,
            'before_score':bs,
            'after_score':ass,
            'score_gain':ass-bs,
            'before_utility':bm['utility_mean'],
            'after_utility':am['utility_mean'],
            'utility_gain':am['utility_mean']-bm['utility_mean'],
            'before_worst_decile':bm['utility_worst_decile'],
            'after_worst_decile':am['utility_worst_decile'],
            'before_rfgc':bm['robust_capacity_mean'],
            'after_rfgc':am['robust_capacity_mean'],
            'rfgc_gain':am['robust_capacity_mean']-bm['robust_capacity_mean'],
            'before_regret':bm['regret_mean'],
            'after_regret':am['regret_mean'],
            'regret_reduction':bm['regret_mean']-am['regret_mean'],
            'before_support':bm['raw_support_mean'],
            'after_support':am['raw_support_mean'],
            'accepted_changes':sum(1 for x in hist if x['accepted']),
            'capability_digest_unchanged':policy.digest()==digest_before,
            **{f'w{i}':w for i,w in enumerate(after.weights)}
        })

df=pd.DataFrame(rows)
out=Path('/mnt/data/FGC_Growth_Agent/results/multiseed_benchmark.csv')
df.to_csv(out,index=False)
summary={
    'seeds':len(df),
    'mean_score_gain':float(df.score_gain.mean()),
    'min_score_gain':float(df.score_gain.min()),
    'mean_utility_gain':float(df.utility_gain.mean()),
    'mean_rfgc_gain':float(df.rfgc_gain.mean()),
    'mean_regret_reduction':float(df.regret_reduction.mean()),
    'mean_accepted_changes':float(df.accepted_changes.mean()),
    'all_capability_digests_unchanged':bool(df.capability_digest_unchanged.all()),
    'runs_improved':int((df.score_gain>0).sum()),
    'mean_before':{
        'score':float(df.before_score.mean()),
        'utility':float(df.before_utility.mean()),
        'worst_decile':float(df.before_worst_decile.mean()),
        'rfgc':float(df.before_rfgc.mean()),
        'regret':float(df.before_regret.mean()),
        'support':float(df.before_support.mean()),
    },
    'mean_after':{
        'score':float(df.after_score.mean()),
        'utility':float(df.after_utility.mean()),
        'worst_decile':float(df.after_worst_decile.mean()),
        'rfgc':float(df.after_rfgc.mean()),
        'regret':float(df.after_regret.mean()),
        'support':float(df.after_support.mean()),
    }
}
Path('/mnt/data/FGC_Growth_Agent/results/multiseed_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
