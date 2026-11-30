"""Build a two-column research draft from paired predictions and editable XML."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from sklearn.metrics import f1_score
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
subjects = [f"A{k:02}" for k in range(1,8)]
methods = {"CSP": "paired_benchmark/csp_lda/{s}", "Last16":"cnn_lstm_development_folds/{s}/hidden16",
           "Last64":"cnn_lstm_development_folds/{s}/hidden64", "Mean16":"cnn_lstm_temporal_mean_folds/{s}/hidden16"}
if all((RESULTS/f"paired_benchmark/eegnet/{s}/outer_metrics.json").exists() for s in subjects):
    methods["EEGNet"] = "paired_benchmark/eegnet/{s}"
scores = []
for s in subjects:
    row = []
    with np.load(RESULTS/f"cnn_lstm_development_folds/{s}/fold.npz") as fold:
        ids = fold["outer"]
    labels = None
    for directory in methods.values():
        path = RESULTS/directory.format(s=s)
        with np.load(path/"outer_predictions.npz") as z:
            assert np.array_equal(ids,z["source_indices"]) and len(ids)==288
            if labels is None:
                labels=z["y_true"]
            assert np.array_equal(labels,z["y_true"])
            f = f1_score(labels,z["y_pred"],average="macro")
            assert np.isclose(f,json.loads((path/"outer_metrics.json").read_text())["macro_f1"])
            row.append(f)
    scores.append(row)
means = np.mean(scores,axis=0)
doc = ET.parse(HERE/"manuscript.xml").getroot()
pdf = Canvas(str(HERE/"motor_imagery_draft.pdf"), pagesize=(612,792))
pdf.setTitle(doc.findtext("title"))
width = 258
for i,col in enumerate(doc.findall("column")):
    x = 40 if i%2==0 else 314
    y = 675 if i<2 else 735
    if i%2==0:
        pdf.setFont("Helvetica",8)
        pdf.drawString(40,763,"MOTOR IMAGERY EEG   /   RESEARCH DRAFT")
        pdf.drawRightString(572,763,"TEAM REVIEW   /   "+str(i//2+1))
        pdf.line(40,755,572,755)
        if i==0:
            title=Paragraph(doc.findtext("title"),ParagraphStyle("t",fontName="Times-Bold",fontSize=19,leading=21))
            _,h=title.wrap(532,100)
            title.drawOn(pdf,40,742-h)
    for item in col:
        if item.tag=="table":
            data=[["Fold",*methods]]+[[s,*[f"{v:.3f}" for v in row]] for s,row in zip(subjects,scores)]
            data.append(["Mean",*[f"{v:.3f}" for v in means]])
            p=Table(data,colWidths=[width/len(data[0])]*len(data[0]))
            p.setStyle(TableStyle([("FONT",(0,0),(-1,-1),"Helvetica",7.6),("ALIGN",(1,0),(-1,-1),"RIGHT"),
                                    ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e5edf3")),
                                    ("LINEABOVE",(0,-1),(-1,-1),.5,colors.grey)]))
        else:
            heading=item.tag=="h"
            size=11 if heading else 7.9 if item.tag=="ref" else 9.7
            p=Paragraph(item.text.replace("{csp}",f"{means[0]:.4f}"),ParagraphStyle("b",fontName="Times-Bold" if heading else "Times-Roman",fontSize=size,leading=size*1.17))
        _,h=p.wrap(width,750)
        y-=h
        assert y>35,(i,item.tag,y)
        p.drawOn(pdf,x,y)
        y-=6
    if i%2: pdf.showPage()
pdf.save()
def tex_text(value):
    return value.replace("&",r"\&").replace("%",r"\%").replace("_",r"\_").replace("{csp}",f"{means[0]:.4f}")

lines = [r"\documentclass[conference]{IEEEtran}", r"\begin{document}",
         r"\title{"+doc.findtext("title")+"}",r"\author{Anonymous team review draft}",r"\maketitle"]
for col in doc.findall("column"):
    for item in col:
        if item.tag=="table":
            lines.extend([r"\begin{table}[ht]\centering\caption{Participant-wise macro-F1 on the development folds.}",
                          r"\begin{tabular}{l"+"r"*len(methods)+"}",r"\hline"])
            lines.extend(" & ".join(row)+r" \\" for row in data)
            lines.extend([r"\hline\end{tabular}\end{table}"])
        elif item.tag=="h":
            name=item.text
            if name=="Abstract":
                lines.append(r"\begin{abstract}")
            elif name=="I. Introduction":
                lines.extend([r"\end{abstract}",r"\section{Introduction}"])
            else:
                lines.append(r"\section*{"+tex_text(name)+"}")
        else:
            lines.extend([tex_text(item.text),""])
(HERE/"motor_imagery_draft.tex").write_text("\n".join(lines+[r"\end{document}"])+"\n")
print(dict(zip(methods,means)))
