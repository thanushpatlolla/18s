"""How the observed discrepancy moved relative to the checkpoint prediction."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from verify_scores import DATA, read

rows=read('quartic-drift.csv')
ratio=np.array([float(r['observed_over_assumed']) for r in rows])
cosine=np.array([float(r['drift_cosine']) for r in rows])
fig,ax=plt.subplots(figsize=(7.4,4.5),layout='constrained')
for hit,color,label in [(False,'#557e93','Stayed below 1%'),(True,'#b05332','Crossed 1%')]:
    mask=np.array([(int(r['actual_time'])<=64)==hit for r in rows])
    ax.scatter(ratio[mask],cosine[mask],s=16,alpha=.65,color=color,linewidth=0,label=label)
ax.axvline(1,ls='--',lw=1,color='#555');ax.axhline(0,ls=':',lw=1,color='#555')
ax.set_xscale('log');ax.set_ylim(-1.05,1.05)
ax.set_xlabel('Observed change in the error vector / predicted change in length')
ax.set_ylabel('Agreement with predicted direction (cosine)')
ax.set_title('Did the error keep growing in the predicted direction?',loc='left',weight='bold')
ax.legend(frameon=False,loc='lower right')
ax.spines[['top','right']].set_visible(False)
fig.savefig(DATA.parent/'drift-check.png',dpi=160)
