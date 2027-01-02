"""Local single-run Bedrock guard: conservative double-public-rate nanodollar ceilings.
A reservation survives interruption; no automatic retry, no unmetered SDK call.
"""
import json,math,os,time,threading,hashlib
from pathlib import Path
TITAN="amazon.titan-embed-text-v2:0"
NOVA="apac.amazon.nova-lite-v1:0"
CAP=50_000_000  # USD 0.05, nanodollars
RATES={TITAN:(40,0),NOVA:(120,480)}  # $0.04/M and $0.12/$0.48/M upper rate ceilings
class GuardError(RuntimeError): pass

def append_durable(path,row):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(row,separators=(",",":"),default=str)+"\n");f.flush();os.fsync(f.fileno())

def events(path):
    if not path.exists(): return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

class Guard:
    def __init__(self,path,client):
        self.path=Path(path);self.client=client;self.lock=threading.Lock();self.pace_lock=threading.Lock();self.finished={};self.reservations={};self.last={};self.uncertain=0;self.denials=0
        for e in events(self.path):
            if e["event"]=="reserve": self.reservations[e["id"]]=e
            elif e["event"]=="settle":self.finished[e["id"]]=e
            elif e["event"]=="denied":self.denials+=1
        self.held=sum(self.finished.get(i,{}).get("cost_upper_nano",r["bound_nano"]) for i,r in self.reservations.items())
        if any(i not in self.finished for i in self.reservations): raise GuardError("Unsettled dispatch; no automatic retry")
        self.uncertain=sum(e.get("status")!="ok" for e in self.finished.values())
    def summary(self):
        return {"attempts":len(self.reservations),"settled":len(self.finished),"confirmed":sum(e.get("status")=="ok" for e in self.finished.values()),"uncertain":self.uncertain,"denials":self.denials,"upper_usd":round(self.held/1e9,9)}
    def _deny(self,reason):
        self.denials+=1;append_durable(self.path,{"event":"denied","reason":reason,"time":time.time()});raise GuardError(reason)
    def reserve(self,model,kind,identity,in_bound,out_bound):
        rate_in,rate_out=RATES[model]; bound=in_bound*rate_in+out_bound*rate_out
        with self.lock:
            if self.held+bound>CAP:self._deny("budget_exhausted: Approved USD 0.05 cap would be exceeded")
            if self.uncertain>=3:self._deny("Three provider failures; stop dispatch")
            limits={"document_embedding":1030,"query_embedding":60,"nova":300}
            if sum(r["kind"]==kind for r in self.reservations.values())>=limits[kind]:self._deny(f"budget_exhausted: Approved attempt ceiling reached: {kind}")
            if kind!="nova":
                previous=[i for i,r in self.reservations.items() if r["kind"]==kind and r["identity"]==identity]
                if previous:
                    # Only one explicit retry for a positively identified service throttle;
                    # keep the original reservation charged at its conservative bound.
                    settled=self.finished.get(previous[0],{})
                    if len(previous)!=1 or settled.get("status")!="uncertain" or "ThrottlingException" not in settled.get("detail",""):
                        self._deny("Duplicate document/query embedding dispatch refused")
            i=len(self.reservations)+1; row={"event":"reserve","id":i,"model":model,"kind":kind,"identity":identity,"input_bound":in_bound,"output_bound":out_bound,"bound_nano":bound,"time":time.time()};append_durable(self.path,row);self.reservations[i]=row;self.held+=bound
            return i
    def settle(self,i,status,input_tokens=None,output_tokens=None,detail="",request_id=None):
        with self.lock:
            r=self.reservations[i];ri,ro=RATES[r["model"]];actual=(int(input_tokens)*ri+int(output_tokens or 0)*ro) if input_tokens is not None else r["bound_nano"]
            if status!="ok" or input_tokens is None:actual=r["bound_nano"];self.uncertain+=1
            if actual>r["bound_nano"]: self.uncertain=3
            row={"event":"settle","id":i,"status":status,"input_tokens":input_tokens,"output_tokens":output_tokens,"cost_upper_nano":actual,"detail":detail,"request_id":request_id,"time":time.time()};append_durable(self.path,row);self.finished[i]=row;self.held+=actual-r["bound_nano"]
    def pace(self,model,interval):
        with self.pace_lock:
            now=time.monotonic();delay=self.last.get(model,0)+interval-now
            if delay>0: time.sleep(delay)
            self.last[model]=time.monotonic()
    def embed(self,text,kind):
        identity=hashlib.sha256(text.encode()).hexdigest();b=min(8192,len(text.encode())+128);i=self.reserve(TITAN,kind,identity,b,0)
        try:
            self.pace(TITAN,.95)
            result=self.client.invoke_model(modelId=TITAN,body=json.dumps({"inputText":text,"dimensions":1024,"normalize":True}),contentType="application/json",accept="application/json")
            payload=json.loads(result["body"].read());tokens=payload.get("inputTextTokenCount");vec=payload["embedding"]
            if not isinstance(tokens,int) or len(vec)!=1024 or not all(math.isfinite(float(v)) for v in vec) or not .98<math.sqrt(sum(float(v)**2 for v in vec))<1.02:raise ValueError("Invalid Titan vector or usage receipt")
        except Exception as e:
            self.settle(i,"uncertain",detail=type(e).__name__+":"+str(e)[:160]);raise
        self.settle(i,"ok",tokens,0,request_id=result.get("ResponseMetadata",{}).get("RequestId"));return identity,vec,tokens
    def converse(self,**kwargs):
        if kwargs.get("modelId")!=NOVA:raise GuardError("Unapproved model")
        maximum=kwargs.get("inferenceConfig",{}).get("maxTokens")
        if not isinstance(maximum,int) or not 0<maximum<=2048:raise GuardError("Explicit bounded output required")
        encoded=json.dumps(kwargs,ensure_ascii=False,default=str).encode();ident=hashlib.sha256(encoded).hexdigest();i=self.reserve(NOVA,"nova",ident,len(encoded)+512,maximum)
        try:
            self.pace(NOVA,4.0);response=self.client.converse(**kwargs);usage=response.get("usage",{});it,ot=usage.get("inputTokens"),usage.get("outputTokens")
            if not isinstance(it,int) or not isinstance(ot,int):raise ValueError("Provider usage missing")
        except Exception as exc:
            self.settle(i,"uncertain",detail=type(exc).__name__+":"+str(exc)[:160]);raise
        self.settle(i,"ok",it,ot,request_id=response.get("ResponseMetadata",{}).get("RequestId"));return response
