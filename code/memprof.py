import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import os, sys, resource, json
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
sys.argv=["forecast.py","base","none"]
exec(open(os.path.join(ROOT, "code", "forecast.py")).read().split("if STAGE in")[0])
base=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
m=build("lstm"); m.fit(Xtr,Ytr,epochs=2,batch_size=64,verbose=0)
train=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
m.predict(Xte,batch_size=512,verbose=0)
inf=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
json.dump(dict(after_data_MB=base,after_training_MB=train,after_inference_MB=inf),open(os.path.join(ROOT, "results", "peak_memory.json"),"w"))
print(base,train,inf)
