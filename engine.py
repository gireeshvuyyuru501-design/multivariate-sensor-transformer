import math, random, statistics, hashlib, json, sqlite3, tempfile, pathlib, collections, time, heapq, re, itertools, hmac
from statistics import mean, median

def result(metrics, chart, points, columns, rows, note):
    return dict(metrics=metrics, chart=chart, points=points, columns=columns, rows=rows, note=note)
def pct(x): return f'{100*x:.1f}%'
def f(x): return f'{x:.3f}'
def mae(a,b): return mean(abs(x-y) for x,y in zip(a,b))
def accuracy(a,b): return mean(x==y for x,y in zip(a,b))
def sigmoid(x): return 1/(1+math.exp(-max(-30,min(30,x))))
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def percentile(a,q): return sorted(a)[min(len(a)-1,max(0,math.ceil(q*len(a))-1))]

def run(s):
    r=random.Random(154);series=[(math.sin(i*.18)+r.gauss(0,.10),math.cos(i*.18)+r.gauss(0,.12),math.sin(i*.18+.28)+r.gauss(0,.08*s)) for i in range(110)];rows=[];points=[];a=[];b=[]
    for i in range(25,109):
        query=series[i][:2]; candidates=list(range(max(0,i-35),i)); weights=[math.exp(3*dot(query,series[j][:2])) for j in candidates];p=sum(w*series[j+1][2] for w,j in zip(weights,candidates))/sum(weights);v=series[i+1][2];pers=series[i][2];a.append(abs(v-pers));b.append(abs(v-p));rows.append((i,round(v,3),round(pers,3),round(p,3)));points.append((str(i),v,p))
    assert len(a)==84
    return result([('Sensor channels','3','Correlated noisy signals'),('Attention forecast MAE',f(mean(b)),'Past-only weighted analogs'),('Persistence MAE',f(mean(a)),'Last observed value'),('Forecasts',str(len(rows)),'One step ahead')],('Observed vs attention-weighted forecast','Actual','Forecast'),points[::4],['Index','Observed','Persistence','Attention'],rows,'Analog forecasting with dot-product attention; not a trained Transformer, PyTorch or Lightning.')
