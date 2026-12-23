"""Common physical rollout for the WSL reference and Windows Isaac bridge."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from time import perf_counter
import json
import numpy as np
from nav_metrics import settled, targets


def stats(ms, n):
    if not ms:
        return {}
    x = np.array(ms)
    return dict(p50=float(np.median(x)),p95=float(np.percentile(x,95)),
                miss=float(np.mean(x>30)), solves_s=float(1000*n/x.mean()))


def run(plant, solve, dest, mode="sync", goals=((6,5),(5,6)), ticks=420, drop_at=75):
    if mode not in ("sync","base","lag1","async","state1","state2","inject","deadline","cutoff","predict","async2","async_predict","mismatch","recover"):
        raise ValueError(mode)
    n = len(goals)
    epochs, steps = [0]*n,[0]*n
    history, trace = [[] for _ in goals], [[] for _ in goals]
    previous = [None]*n
    batches, episodes = [], []
    reset=list(range(n))
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        for frame in range(ticks):
            active=[epochs[i]<len(goals[i]) for i in range(n)]
            if not any(active):
                break
            if reset:
                plant.reset(reset)
            batch=[]
            prediction=[]
            tick_start=perf_counter()
            for i in range(n):
                q,v=plant.state(i)
                history[i].append((q,v))
                truth=np.asarray(q[:3])
                age=min(steps[i],1 if mode=="state1" else 2)
                if mode in ("state1","state2","async2","predict","async_predict","mismatch","recover") and active[i]:
                    q,v=history[i][-1-age]
                    if age and mode in ("predict","async_predict","mismatch","recover"):
                        q,v=plant.predict(i,q,v,trace[i][-age:],mode=="mismatch")
                prediction.append(float(np.linalg.norm(truth-q[:3])))
                g=goals[i][min(epochs[i],len(goals[i])-1)]
                batch.append(dict(epoch=min(epochs[i],len(goals[i])-1), step=steps[i],active=active[i],
                                  goal=targets()[g].tolist(),q=q,v=v,
                                  delay=45 if i==0 and frame==drop_at and mode in ("inject","cutoff","recover") else 0))
            def timed(request):
                result=solve(request)
                return result,perf_counter()
            t=perf_counter()
            overlap=mode in ("async","async2","async_predict") and not reset and all(u is not None for u in previous)
            timed_out=False
            if mode in ("cutoff","recover") and not reset and all(u is not None for u in previous):
                future=pool.submit(timed,batch)
                try:
                    reply,done=future.result(timeout=max(0.,.030-(perf_counter()-t)))
                except FutureTimeout:
                    timed_out=True
                    measured=plant.advance(previous)
                    reply,done=future.result(timeout=40)
            elif overlap:
                future=pool.submit(timed,batch)
                measured=plant.advance(previous)
                reply,done=future.result(timeout=40)
            else:
                reply,done=timed(batch)
            latency=1000*(done-t)
            if reply["reset"] != (reset if frame else []):
                raise RuntimeError("reset index mismatch")
            actions=reply["actions"]
            used=[]
            for i,a in enumerate(actions):
                if not active[i]:
                    used.append(previous[i])
                    continue
                if (a["id"],a["epoch"],a["step"])!=(i,epochs[i],steps[i]):
                    raise RuntimeError("wrong environment or stale result")
                hold = (timed_out or mode=="lag1" or (mode=="inject" and frame==drop_at and i==0)
                        or (mode=="deadline" and latency>30 and i==0 and not reset))
                # Cap holds at one tick, then apply the newest reply to avoid starvation.
                if previous[i] is not None and (overlap or hold):
                    used.append(previous[i])
                else:
                    used.append(a)
                if used[-1]["epoch"] != epochs[i] or steps[i]-used[-1]["step"]>1:
                    raise RuntimeError("expired command")
                if not overlap and hold and mode in ("inject","deadline","cutoff","recover") and used[-1] is not a:
                    previous[i]=None
                else:
                    previous[i]=a
            if not overlap and not timed_out:
                measured=plant.advance(used)
            batches.append(dict(frame=frame, reset=reset, latency=latency,
                         prediction=prediction, preprocess_ms=1000*(t-tick_start), wall_ms=1000*(perf_counter()-t), batch_ms=reply["batch_ms"],
                         reset_ms=reply["reset_ms"], overlap=overlap, timed_out=timed_out))
            reset=[]
            for i,row in enumerate(measured):
                if not active[i]:
                    continue
                a=used[i]
                row.update(stopping=a["stopping"], applied=a["step"], step=steps[i],
                           solve_ms=actions[i]["ms"], maps=a["maps"], u=a["u"],
                           defect=a["defect"],epoch=epochs[i])
                trace[i].append(row)
                steps[i]+=1
                goal=np.asarray(batch[i]["goal"])
                bad = (not .18<row["xyz"][2]<.50 or row["other"] or row["up"]<.75 or row["defect"]>10)
                success=not bad and settled(trace[i],goal)
                if bad or success or frame==ticks-1:
                    end=dict(env=i,epoch=epochs[i],goal=goal.tolist(),steps=steps[i],
                             status="physical" if bad else "settled" if success else "budget",
                             error=float(np.linalg.norm(goal-row["xyz"][:2])),rows=trace[i])
                    episodes.append(end)
                    print("EP",mode,i,epochs[i],steps[i],end["status"],round(end["error"],4),flush=True)
                    epochs[i]+=1
                    if epochs[i]<len(goals[i]):
                        reset.append(i)
                        steps[i]=0
                        previous[i]=None
                        trace[i],history[i]=[],[]
                    else:
                        previous[i]=a
    seconds=perf_counter()-start
    steady=[b for b in batches[5:] if not b["reset"]]
    summary=dict(mode=mode,n=n,ticks=len(batches),seconds=seconds,
                 active_s=sum(e["steps"] for e in episodes)/seconds,
                 latency=stats([b["latency"] for b in steady],n),
                 wall=stats([b["wall_ms"] for b in steady],n))
    print("SUMMARY",json.dumps(summary),flush=True)
    dest.write_text(json.dumps(dict(summary=summary,batches=batches,episodes=episodes),allow_nan=False))
