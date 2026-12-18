"""Zero-action TD3 for VSM first-slip events. Julia workers need no policy weights."""
import argparse
import csv
import json
import os
import subprocess
from pathlib import Path
import numpy as np
import torch
from agent.TD3_multiCritic32 import Agent, ReplayMemory
from vsm_inputs import VSMInputs
from vsm_resume import restore, copy_history, save_resume


class EventReplay(ReplayMemory):
    def __init__(self):
        super().__init__(27, 1, 10000, 2)
        self.not_done = np.zeros_like(self.reward)


def decode(line, case):
    if not line or line.startswith('ERROR'):
        raise ValueError(line.strip() or 'Julia exited')
    values = np.fromstring(line, sep=',')
    times = values[:2]
    states = values[2:].reshape(-1, 27)
    expected = min(case.horizon_s, np.ceil(times.max()))
    if (len(states) != expected+1 or states[0,22] != case.conductance
            or not np.all(states[1:,22] == case.actual_g) or not np.isfinite(states).all()
            or not np.allclose(states[:,23], (case.horizon_s-np.arange(len(states)))/10)
            or not np.array_equal(states[:,24:26], np.arange(len(states))[:,None]>=times)):
        raise ValueError('Invalid rollout')
    return times, states


def ingest(agent, states, clock, interval):
    for i, (s, nxt) in enumerate(zip(states, states[1:]), 1):
        reward = nxt[24:26]-s[24:26]
        done = np.maximum(nxt[24:26], float(i == len(states)-1))
        agent.replay_memory.add(s, [0.], nxt, reward, done)
        clock['steps'] += 1
        if not clock['ready']:
            continue
        clock['eligible'] += 1
        if clock['eligible'] % interval == 0:
            agent.update_step()
            clock['updates'] += 1
    clock['episodes'] += 1
    if clock['episodes'] >= 30 and len(agent.replay_memory)>500:
        clock['ready'] = True


def save(agent, clock, out, name):
    tmp = out/(name+'.tmp')
    torch.save({'actor-weights':agent.actor.state_dict(), 'critic-weights':agent.critic.state_dict(),
                'clock':clock}, tmp)
    tmp.replace(out/name)


def train(args):
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    opts = dict(ACTOR_LEARN_RATE=3e-5, CRITIC_LEARN_RATE=1e-4, DISCOUNT=1.,
                MINIBATCH_SIZE=256, POLICY_FREQ=4, TAU=.005, POLICY_NOISE=.05)
    agent = Agent(27,1,0.,2,**opts)
    agent.replay_memory = EventReplay()
    params = dict(vars(args), **opts, L2=5.03, dt=1, fault_G='U(15,25)',
                  fault_duration='N(0.20,0.02^2) s, resample outside (0,1)',
                  G_error='N(0,0.005^2) pu, no clipping', initial_state='forecast equilibrium', 
                  P=[.5,1], G=[2.55,2.605], B=1., horizon='round(clip(N(20,3^2),10,30))',
                  time_divisor=10, replay=10000, prefill='30 valid episodes and >500 steps')
    (out/'params.json').write_text(json.dumps(params,indent=2))
    clock = dict(episodes=0,steps=0,eligible=0,updates=0,ready=False,failed=0)
    if args.resume:
        clock,last=restore(agent,args.resume,args.replay_archive,rng,args.update_every)
        if clock['episodes']>=args.episodes:
            raise ValueError('Target already reached')
        print('Restored',clock,flush=True)
    cmd=[os.environ.get('VSM_JULIA','julia'),'--project=model',
         '-t',str(args.workers),'vsm_rollout.jl']
    def submit(n):
        cases=[VSMInputs.sample(rng) for _ in range(min(args.workers,n))]
        if cases:
            proc.stdin.write(';'.join(c.request() for c in cases)+'\n')
            proc.stdin.flush()
        return cases
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc, \
            (out/'episodes.csv').open('w',buffering=1) as stream:
        print('Julia PID',proc.pid,params,flush=True)
        writer=csv.writer(stream)
        writer.writerow([*clock,'p','G','T','t_acc','t_dec','q_acc','q_dec','G_error','G_actual','G_fault','duration_s','V5_plan'])
        if args.resume:
            copy_history(args.resume,writer,clock,last)
            save_resume(agent,clock,out)
        cases=submit(args.episodes-clock['episodes'])
        while cases:
            lines=[proc.stdout.readline() for _ in cases]
            if not all(lines):
                raise RuntimeError('Julia stopped')
            upcoming=submit(args.episodes-clock['episodes']-len(cases))
            for c,line in zip(cases,lines):
                try:
                    times,states=decode(line,c)
                except ValueError as exc:
                    clock['failed']+=1
                    print(c,exc,flush=True)
                    if clock['failed']>max(10,clock['episodes']//100):
                        raise
                    continue
                q=agent.get_value(states[0])
                if not np.isfinite(q).all():
                    raise RuntimeError('Nonfinite Q')
                ingest(agent,states,clock,args.update_every)
                writer.writerow([*clock.values(),c.p_set1,c.conductance,c.horizon_s,*times,*q,c.load_error,c.actual_g,c.fault_g,c.duration_s,states[0,20]])
                n=clock['episodes']
                if n in (1,30,40) or n%100==0 or n==args.episodes:
                    print(clock,flush=True)
                if n%100==0 or n==args.episodes:
                    save_resume(agent,clock,out)
                if n==40 or n%500==0 or n==args.episodes:
                    save(agent,clock,out,'agent-'+str(n))
            cases=upcoming or submit(args.episodes-clock['episodes'])
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError('Julia failed')
    (out/'completed.txt').write_text(json.dumps(clock))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--episodes',type=int,default=100000)
    parser.add_argument('--workers',type=int,default=7)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--update-every',type=int,default=2)
    parser.add_argument('--resume')
    parser.add_argument('--replay-archive')
    args=parser.parse_args()
    if min(args.update_every,args.episodes,args.workers)<1:
        parser.error('expected positive counts')
    train(args)
