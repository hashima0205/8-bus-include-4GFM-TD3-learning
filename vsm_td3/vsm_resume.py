"""Restore optimizer and replay data when available; legacy checkpoints need a replay archive."""
from pathlib import Path
import csv
import numpy as np
import torch
from vsm_inputs import VSMInputs


def save_resume(agent, clock, out):
    state = {'clock':clock, 'numpy_rng':np.random.get_state(),
             'torch_rng':torch.get_rng_state(), 'memory':vars(agent.replay_memory)}
    for key in ('actor','critic','actor_optimizer','critic_optimizer','actor_target','critic_target'):
        state[key] = getattr(agent,key).state_dict()
    tmp=out/'resume.tmp'
    torch.save(state,tmp)
    tmp.replace(out/'resume.pt')


def restore(agent, path, replay, rng, interval):
    path = Path(path)
    data = torch.load(path, map_location='cpu', weights_only=not bool(path.name=='resume.pt'))
    clock = data['clock'].copy()
    assert clock['updates']==clock['eligible']//interval
    agent.policy_update_cnt=clock['updates']%agent.policy_freq
    if 'memory' in data:
        for key in ('actor','critic','actor_optimizer','critic_optimizer','actor_target','critic_target'):
            getattr(agent,key).load_state_dict(data[key])
        np.random.set_state(data['numpy_rng'])
        torch.set_rng_state(data['torch_rng'])
        vars(agent.replay_memory).update(data['memory'])
    else:
        for key in ('actor','critic'):
            for suffix in ('','_target'):
                getattr(agent,key+suffix).load_state_dict(data[key+'-weights'])
        with np.load(replay) as archive:
            for key,old in vars(agent.replay_memory).items():
                val=archive[key]
                assert np.shape(old)==val.shape
                setattr(agent.replay_memory,key,val.item() if val.ndim==0 else val)
        # Only ReplayMemory.sample uses numpy's legacy generator. Skip consumed draws.
        for i in range(0,clock['updates'],2048):
            indices=np.arange(i,min(i+2048,clock['updates']))
            sizes=np.minimum(agent.replay_memory.max_size,
                             clock['steps']-clock['eligible']+(indices+1)*interval)
            np.random.randint(0,sizes[:,None],size=(len(indices),agent.MINIBATCH_SIZE))
    assert agent.replay_memory.ptr==clock['steps']%agent.replay_memory.max_size
    assert len(agent.replay_memory)==min(clock["steps"],agent.replay_memory.max_size)
    # Regenerate only consumed episode inputs, excluding any prefetched jobs.
    for _ in range(clock['episodes']+clock['failed']):
        last=VSMInputs.sample(rng)
    return clock,last


def copy_history(path,writer,clock,last):
    with (Path(path).parent/'episodes.csv').open() as f:
        reader=csv.reader(f)
        header=next(reader)
        for i in range(clock['episodes']):
            row=next(reader)
            assert int(row[0])==i+1
            writer.writerow(row)
    record=dict(zip(header,row))
    assert float(record['p'])==last.p_set1 and float(record['G_actual'])==last.actual_g
    assert int(record['updates'])==clock['updates'] and int(record['steps'])==clock['steps']
