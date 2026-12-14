# Figure 4.2: translation quality vs judging quality of the 12 WMT-MIST models
# values from 25June_wmt_mist_segment_correlations_charf.ipynb (Experiment 6)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
models = {  # name: (mean score received as translator, mean system-level corr as judge)
 "GPT-4.1": (83.055, 0.807), "Claude-4": (80.174, 0.709), "DeepSeek-V3": (79.125, 0.693),
 "CommandA": (78.787, 0.691), "Qwen3-235B": (80.828, 0.652), "Llama-4-Maverick": (79.926, 0.589),
 "AyaExpanse-32B": (76.616, 0.509), "Qwen2.5-7B": (64.396, 0.463), "Llama-3.1-8B": (62.653, 0.451),
 "CommandR7B": (58.407, 0.300), "AyaExpanse-8B": (69.324, 0.262), "Mistral-7B": (42.427, 0.115)}
x=[v[0] for v in models.values()]; y=[v[1] for v in models.values()]
rho,p=spearmanr(x,y); print(round(rho,3),p)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
fig,ax=plt.subplots(figsize=(7.2,4.6))
ax.scatter(x,y,s=45,color="#0065BD",zorder=3)
off={"GPT-4.1":(-6,6,'right'),"Claude-4":(-6,6,'right'),"DeepSeek-V3":(-6,-12,'right'),"CommandA":(-6,4,'right'),
     "Qwen3-235B":(6,-12,'left'),"Llama-4-Maverick":(7,-4,"left"),"AyaExpanse-32B":(-7,-4,"right"),
     "Qwen2.5-7B":(6,2,'left'),"Llama-3.1-8B":(6,-10,'left'),"CommandR7B":(6,-4,'left'),
     "AyaExpanse-8B":(6,-4,'left'),"Mistral-7B":(6,-2,'left')}
for n,(a,b) in models.items():
    dx,dy,ha=off[n]; ax.annotate(n,(a,b),xytext=(dx,dy),textcoords="offset points",ha=ha,fontsize=9.5,color="#333333")
ax.set_xlabel("Translation quality (mean score received from the 12 judges)")
ax.set_ylabel("Judging quality\n(mean system-level Spearman with humans)")
ax.text(0.03,0.95,f"Spearman ρ = {rho:.3f}, p < 0.001, n = 12",transform=ax.transAxes,va="top",fontsize=10.5)
for s_ in ("top","right"): ax.spines[s_].set_visible(False)
ax.set_xlim(38,88); ax.set_ylim(0,0.9)
fig.tight_layout(); fig.savefig("fig_4_2_competence.png",dpi=220)
