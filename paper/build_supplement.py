"""Generate the landscape evidence supplement directly from the saved predictions."""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from reportlab.lib import colors
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Table, TableStyle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
pdf = Canvas(str(HERE/"supplementary_material.pdf"), pagesize=(792,612))
pdf.setTitle("Supplementary material: four-class motor imagery across participants")
page = 0


def header(title, description):
    global page
    if page:
        pdf.showPage()
    page += 1
    pdf.setFont("Helvetica",9)
    pdf.drawString(40,582,"MOTOR IMAGERY EEG   /   SUPPLEMENTARY MATERIAL")
    pdf.drawRightString(752,582,f"S{page}")
    pdf.line(40,573,752,573)
    pdf.setFont("Helvetica-Bold",18)
    pdf.drawString(40,537,title)
    pdf.setFont("Helvetica",10)
    pdf.drawString(40,510,description)


def table(rows, top=480):
    t=Table(rows,repeatRows=1)
    t.setStyle(TableStyle([("FONT",(0,0),(-1,-1),"Helvetica",10),
        ("FONT",(0,0),(-1,0),"Helvetica-Bold",10),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#dbe9ed")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f4f7f8")]),
        ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
    w,h=t.wrap(712,500)
    assert w <= 712 and top-h > 25
    t.drawOn(pdf,40,top-h)


def values(y,p):
    return [f"{v:.4f}" for v in (accuracy_score(y,p), f1_score(y,p,average="macro"),
        *f1_score(y,p,labels=range(4),average=None,zero_division=0))]


header("Study design and model inventory","Recorded EEG, cue-locked predictions, four balanced imagery classes. Unit of comparison: participant.")
table([["Protocol","Model(s)","Fit / selection / scoring"],
       ["Development folds","Fixed CSP + shrinkage LDA","1,296 fit; 432 reserved; 288 unseen-person trials"],
       ["Development folds","EEGNet and CNN-LSTM","1,296 fit; 432 for early stopping; 288 outer trials"],
       ["Historical holdout","EEGNet and 64-unit CNN-LSTM","1,512 fit; 504 validation; 576 A08/A09 trials"],
       ["Historical holdout","CSP + shrinkage LDA","1,512 fit; fixed settings; same 576 trials"],
       ["CNN-LSTM tuning","Seven one-change candidates","A01-A07 inner validation only"],
       ["Signal contract","All models","22 channels; 250 Hz; 8-30 Hz; 750-sample crop"],
       ["Prediction","All models","0 left hand; 1 right hand; 2 feet; 3 tongue"]])
methods={"CSP + shrinkage LDA":"paired_benchmark/csp_lda/{s}",
         "CNN-LSTM final state, 16 units":"cnn_lstm_development_folds/{s}/hidden16",
         "CNN-LSTM final state, 64 units":"cnn_lstm_development_folds/{s}/hidden64",
         "CNN-LSTM temporal mean, 16 units":"cnn_lstm_temporal_mean_folds/{s}/hidden16",
         "EEGNet":"paired_benchmark/eegnet/{s}"}
cols=["Participant","Accuracy","Macro-F1","Left F1","Right F1","Feet F1","Tongue F1"]
for name,directory in methods.items():
    rows=[cols]
    for i in range(1,8):
        s=f"A{i:02}"
        p=ROOT/"results"/directory.format(s=s)/"outer_predictions.npz"
        if not p.exists():
            continue
        with np.load(p) as z, np.load(ROOT/f"results/cnn_lstm_development_folds/{s}/fold.npz") as fold:
            assert np.array_equal(z["source_indices"],fold["outer"])
            rows.append([s,*values(z["y_true"],z["y_pred"])])
    if len(rows)==8:
        header(name,"Outer-fold results. Each row represents 288 trials from one participant, 72 per class.")
        table(rows)
header("CNN-LSTM validation experiment catalog","Each change is relative to the original 16-unit last-state model. This table uses only development validation scores.")
with (ROOT/"results/cnn_lstm_tuning/catalog.csv").open() as f:
    rows=[["Configuration","Best epoch","Completed","Macro-F1","Accuracy","Loss"]]
    for r in csv.reader(f):
        if r[0]!="configuration":
            rows.append(r[:3]+[f"{float(x):.4f}" for x in r[3:]])
    table(rows)
with np.load(ROOT/"handoff/presentation/scoring.npz") as z:
    for name in ("csp_lda","eegnet","cnn_lstm"):
        header("Historical holdout: "+name,"Final frozen predictions. Class order: left hand, right hand, both feet, tongue.")
        rows=[cols]
        for s in ("A08","A09","Pooled"):
            mask=z["subjects"]==s if s!="Pooled" else np.ones(576,bool)
            rows.append([s,*values(z["y_true"][mask],z[name][mask])])
        table(rows)
        cm=confusion_matrix(z["y_true"],z[name],labels=range(4))
        table([["Actual / predicted","Left","Right","Feet","Tongue"]]+
              [[label,*row.tolist()] for label,row in zip(["Left","Right","Feet","Tongue"],cm)],top=310)
header("Paired differences across development participants",
       "Temporal-mean CNN-LSTM minus CSP-LDA in outer macro-F1. One bar per participant; positive values favor the recurrent model.")
for i in range(1,8):
    s=f"A{i:02}"
    def score(folder):
        return json.loads((ROOT/"results"/folder/"outer_metrics.json").read_text())["macro_f1"]
    delta = score(f"cnn_lstm_temporal_mean_folds/{s}/hidden16")-score(f"paired_benchmark/csp_lda/{s}")
    y=450-(i-1)*47
    pdf.setFillColor(colors.black)
    pdf.drawString(80,y,s)
    center=385
    pdf.line(center,y-6,center,y+17)
    pdf.setFillColor(colors.HexColor("#287c78" if delta>=0 else "#a45739"))
    end=center+delta*1900
    pdf.rect(min(center,end),y-1,abs(end-center),12,stroke=0,fill=1)
    pdf.setFillColor(colors.black)
    pdf.drawRightString(710,y,f"{delta:+.4f}")
pdf.drawString(80,88,"Descriptive paired differences on reused development participants. Neural fits use one seed.")
pdf.save()
print(f"Built {page} supplementary pages")
