"""Optimize the tactical model independently of V11."""
from .v11_train import batch,save,score,ROOT,Guard,ThreadPoolExecutor,torch,np
from .v11_policy import STD,LOW,HIGH
from .v12_policy import Tactician

RUN=ROOT/"iron-a0-v12"
INIT=np.array([2.4, .7, -2.6, 1., .79, 1., 1.25, .84, 1., .2, .6, .18])


def train(net,pool):
    center=INIT.copy()
    scale=STD.copy()
    champions=[]
    for epoch in range(4):
        net.guard(True)
        folder=RUN/f"train{epoch}"
        seeds=[f"L12TR{epoch}{j:05}" for j in range(16)]
        rng=np.random.default_rng(12140+epoch)
        population=[center.tolist()]+np.clip(rng.normal(center,scale,(5,len(INIT))),LOW,HIGH).tolist()
        results=[]
        for i,w in enumerate(population):
            rows=batch(net,pool,folder/f"p{i}",seeds,w)
            results.append(float(np.mean(list(map(score,rows)))))
        best=np.argsort(-np.array(results),kind="stable")[:2]
        elite=np.array(population)[best]
        center=.25*center+.75*elite.mean(axis=0)
        scale=np.maximum(.32*STD,.55*scale+.45*elite.std(axis=0))
        champions.append(elite[0].tolist())
        save(folder/"checkpoint.json",dict(fitness=results,champion=champions[-1],
                                          center=center.tolist(),std=scale.tolist()))
    candidates=champions+[center.tolist(),INIT.tolist()]
    seeds=[f"L11VAL{j:05}" for j in range(64)]
    values=[]
    for i,w in enumerate(candidates):
        rows=batch(net,pool,RUN/"validation"/f"p{i}",seeds,w)
        values.append(float(np.mean(list(map(score,rows)))))
    ranking=np.argsort(-np.array(values),kind="stable").tolist()
    save(RUN/"frozen.json",dict(fitness=values,candidates=candidates,ranking=ranking,
                                 theta=candidates[ranking[0]]))
    print("frozen",ranking,values,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    guard=Guard()
    guard(True)
    with ThreadPoolExecutor(16) as pool:
        train(Tactician(ROOT,guard),pool)

