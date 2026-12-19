"""Wait for a training run (stop it if MemAvailable < 1.5 GB for 60 s or disk free < 12 GB), pick a checkpoint on seed 1000,
then confirm it against the old one on seeds 7, 42, 123. Judged on world-frame travel, heading and leg balance
(keep_rule.py). Never writes to the repo.

Usage: score_gc.py EXPERIMENT                 (wait, then score logs/EXPERIMENT)
       score_gc.py --compare CHECKPOINT       (score one checkpoint against the old one now)"""
import contextlib, io, os, re, shutil, signal, subprocess, sys, time, glob
COMPARE=sys.argv[1]=="--compare"
REPO="/home/asimov/op3-bipedal-rl"; R="/home/asimov/retrain_op3"; EXP=sys.argv[1]; PY=f"{REPO}/.venv/bin/python3"
OLD=f"{REPO}/checkpoints/op3_walk_mujoco_best.pt"
log=lambda m: print(m,flush=True) if COMPARE else open(f"{R}/progress_{EXP}.log","a").write(time.strftime("%F %T ")+m+"\n")
pids=lambda: subprocess.run(["pgrep","-f",f"^python scripts/train_ppo_mujoco.*{EXP}"],capture_output=True,text=True).stdout.split()
mem=lambda: int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1])//1024
reason=""; low=0
if not COMPARE:
    while pids():
        time.sleep(15); low=low+15 if mem()<1500 else 0; disk=shutil.disk_usage("/").free/2**30
        if low>=60: reason=f"MemAvailable {mem()}MB < 1500MB for 60s"
        elif disk<12: reason=f"disk free {disk:.1f}G < 12G"
        if reason:
            log("STOP: "+reason)
            for p in pids(): os.kill(int(p),signal.SIGINT)
            time.sleep(40); break
    log("training ended "+reason)

sys.path[:0]=[R,REPO,f"{REPO}/scripts"]
import numpy as np, torch
from keep_rule import summarize, failures, rank
from op3_rl.mujoco_env import OP3MujocoVecEnv
from diagnose_foot_asymmetry import summarize_gait
from rsl_rl.modules import ActorCritic
# (forward command m/s, yaw command rad/s)
COMMANDS=[(0.1,0.0),(0.15,0.0),(0.2,0.0),(-0.1,0.0),(-0.15,0.0),(0.15,0.2),(0.15,-0.2)]
STEPS,WARMUP=1000,50

def rollout(sd,cmd_x,cmd_yaw,seed):
    np.random.seed(seed); torch.manual_seed(seed)
    env=OP3MujocoVecEnv(num_envs=1,device="cpu",lin_vel_x_range=(cmd_x,cmd_x),ang_vel_z_range=(cmd_yaw,cmd_yaw),
                        gait_clock=sd["actor.0.weight"].shape[1]==74)
    obs,_=env.reset()
    with contextlib.redirect_stdout(io.StringIO()):
        p=ActorCritic(obs,{"policy":["policy"],"critic":["policy"]},20,actor_obs_normalization=True,critic_obs_normalization=True,
                      actor_hidden_dims=[128]*3,critic_hidden_dims=[128]*3,activation="elu")
    p.load_state_dict(sd); p.eval()
    d=env.datas[0]; left,right,speed,xy,yaw=[],[],[],[],[]; fell=False
    with torch.inference_mode():
        for _ in range(STEPS):
            obs,_,done,extras=env.step(p.act_inference(obs))
            if done[0]: fell=not bool(extras["time_outs"][0]); break
            a,b=[env._foot_contact_force(d,i) for i in env._feet_body_ids]; left.append(a); right.append(b)
            speed.append(env._quat_rotate_inverse(d.qpos[3:7],d.qvel[0:3])[0]); xy.append(d.qpos[:2].copy())
            w,x,y,z=d.qpos[3:7]; yaw.append(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    if not left: left,right,speed=[0.0],[0.0],[0.0]   # fell on the first step
    k=WARMUP if len(left)>WARMUP+1 else 0
    r=summarize_gait(left[k:],right[k:],speed[k:],cmd_x,fell,xy=xy[k:],yaw=yaw[k:],dt=env.dt)
    r.setdefault("net_distance_m",0.0); r.setdefault("heading_change_deg",0.0)
    r.update(cmd_x=cmd_x,cmd_yaw=cmd_yaw,fell=fell,seconds=env.dt*(len(left[k:])-1))
    return r

def score(ck,seeds):
    if mem()<1500: sys.exit(f"ABORT scoring: MemAvailable {mem()} MB < 1500")
    sd=torch.load(ck,map_location="cpu",weights_only=False)["model_state_dict"]
    return summarize([rollout(sd,x,w,s) for x,w in COMMANDS for s in seeds])

def table(s):
    t="| x | yaw | falls | travel | heading err deg | speed err | imbalance | even |\n|---|---|---|---|---|---|---|---|\n"
    for (x,w),v in s.items():
        tr="-" if v["travel"] is None else f"{v['travel']:.2f}"
        t+=f"| {x:+.2f} | {w:+.2f} | {v['falls']}/{v['n']} | {tr} | {v['heading_err']:.0f} | {v['speed_err']:.3f} | {v['imbalance']:.3f} | {v['even']}/{v['n']} |\n"
    return t

if COMPARE:
    ck=sys.argv[2]; old=score(OLD,(7,42,123)); new=score(ck,(7,42,123)); why=failures(new,old)
    print(f"## old\n{table(old)}\n## {ck}\n{table(new)}\nVerdict: {'KEEP NEW' if not why else 'KEEP OLD'}")
    for w in why: print("-",w)
    sys.exit()
it=lambda f:int(re.search(r"model_(\d+)",f).group(1))
cks=sorted(glob.glob(f"{REPO}/logs/{EXP}/model_*.pt"),key=it)
cands=sorted(set([c for c in cks if it(c)%1000==0 and it(c)>0]+cks[-3:]),key=it)
old_sel=score(OLD,(1000,)); rows=[]
for c in cands:
    s=score(c,(1000,)); why=failures(s,old_sel); rows.append((rank(s,old_sel),c,s,why))
    log(f"{os.path.basename(c)} failed_checks={len(why)} falls={sum(v['falls'] for v in s.values())} even={sum(v['even'] for v in s.values())}")
best=min(rows,key=lambda r:r[0])[1]
old=score(OLD,(7,42,123)); new=score(best,(7,42,123)); why=failures(new,old)
shutil.copy(OLD if why else best,f"{R}/best_kept.pt")
with open(f"{R}/summary_{EXP}.md","w") as f:
    f.write(f"# {EXP}\n\n20 s runs on world-frame travel, heading and leg balance (rules in keep_rule.py).\n{'Stopped early: '+reason if reason else ''}\n\n## Selection (seed 1000)\n| checkpoint | failed checks |\n|---|---|\n")
    for r in rows: f.write(f"| {os.path.basename(r[1])} | {len(r[3])} |\n")
    f.write(f"\n## Seeds 7, 42, 123: old\n{table(old)}\n## Seeds 7, 42, 123: {os.path.basename(best)}\n{table(new)}\n")
    f.write("".join(f"- {w}\n" for w in why))
    f.write(f"\n**Kept: {'OLD' if why else 'NEW'}** (copied to {R}/best_kept.pt). Repo checkpoints/ untouched.\n")
log("summary written")
