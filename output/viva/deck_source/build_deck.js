// Final viva deck (10 slides), same visual language as the interim viva deck.
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");
const { applyTheme } = require("/root/.claude/skills/synced/c73da785-e2a9-41dc-b8e8-63eea1c3ad43_02b1e0bf-31b7-4cf7-993e-4502bb9a7799/pptx/scripts/apply_theme.js");

const V = __dirname;
const OUT = process.argv[2] || path.join(V, "Final_Viva_E187041.pptx");
const THEME = {
  name: "Viva E187041",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1C2733", lt1: "FFFFFF", dk2: "16263A", lt2: "F2F5F8",
    accent1: "2A9D8F", accent2: "1E3A5F", accent3: "D98A2B", accent4: "E11D48", accent5: "5A6675", accent6: "9AA5B8",
    hlink: "1E3A5F", folHlink: "5A6675",
  },
};
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in, as the interim deck
pres.title = "Final Viva - Brain Tumour MRI Classification with Explainable AI";
pres.author = "Pattiyage Shehan Kavishka";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const FOOT = "Shehan Kavishka  ·  E187041  ·  CS6P05ES Final Viva";
const b64 = (p) => "image/png;base64," + fs.readFileSync(p).toString("base64");

pres.defineSlideMaster({
  title: "DARK",
  background: { color: THEME.colors.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.6, w: 12.1, h: 1.9, fontFace: "Cambria", fontSize: 38, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: THEME.colors.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.38, w: 12.1, h: 0.8, fontFace: "Cambria", fontSize: 30, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: 0.6, y: 7.05, w: 8, h: 0.3, fontFace: "Calibri", fontSize: 9, color: THEME.colors.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.23, y: 7.05, w: 0.5, h: 0.3, fontFace: "Calibri", fontSize: 9, color: THEME.colors.accent5, align: "right" },
});

function bullets(slide, items, opt) {
  slide.addText(items.map((t, i) => ({ text: t, options: { bullet: { indent: 16 }, breakLine: i < items.length - 1 } })),
    { isTextBox: true, fontFace: "Calibri", fontSize: 15, color: C.text1, paraSpaceAfter: 7, valign: "top", margin: 0, ...opt });
}
function stat(slide, x, y, w, big, label, color, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 1.18, fill: { color: C.background2 }, line: { color: C.background2 }, rectRadius: 0.08, objectName: name + " card" });
  slide.addText(big, { isTextBox: true, x: x + 0.2, y: y + 0.08, w: w - 0.4, h: 0.62, fontFace: "Cambria", fontSize: 30, bold: true, color: color, margin: 0, valign: "middle", objectName: name + " value" });
  slide.addText(label, { isTextBox: true, x: x + 0.2, y: y + 0.68, w: w - 0.4, h: 0.44, fontSize: 12, color: C.accent5, margin: 0, valign: "top", objectName: name + " label" });
}
function video(slide, name, x, y, w) {
  const h = w * 9 / 16;
  slide.addShape(pres.shapes.RECTANGLE, { x: x - 0.04, y: y - 0.04, w: w + 0.08, h: h + 0.08, fill: { color: C.background2 }, line: { color: THEME.colors.accent6, width: 0.75 }, objectName: name + " frame" });
  slide.addMedia({ type: "video", path: path.join(V, "anim", name + ".mp4"), cover: b64(path.join(V, "anim", "poster_" + name + ".png")), x, y, w, h, objectName: name + " animation" });
}

// ---------- 1. Title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Introduction" });
s.addText("FINAL VIVA", { isTextBox: true, x: 0.6, y: 0.75, w: 4, h: 0.4, fontSize: 14, bold: true, color: C.accent1, charSpacing: 4, margin: 0 });
s.addText("A Comparative Analysis of Ensemble Learning, Fine-Tuned Models and CNNs for Multi-Class Disease Prediction in Medical Imaging", { placeholder: "title" });
s.addText("An integrated framework with explainable AI for brain tumour MRI", { isTextBox: true, x: 0.6, y: 3.55, w: 12, h: 0.45, fontSize: 18, italic: true, color: C.accent6, margin: 0 });
[["glioma", "Glioma"], ["meningioma", "Meningioma"], ["pituitary", "Pituitary"], ["notumor", "No tumour"]].forEach(([f, lab], i) => {
  const x = 8.0 + i * 1.2;
  s.addImage({ path: path.join(V, "img", f + ".png"), x, y: 4.55, w: 1.05, h: 1.05, rounding: true, altText: lab + " MRI slice" });
  s.addText(lab, { isTextBox: true, x: x - 0.1, y: 5.65, w: 1.25, h: 0.3, fontSize: 11, color: C.accent6, align: "center", margin: 0 });
});
s.addText([
  { text: "Pattiyage Shehan Kavishka", options: { bold: true, fontSize: 16, breakLine: true } },
  { text: "E187041  ·  BSc (Hons) Data Science (Top-Up)", options: { breakLine: true } },
  { text: "Supervisor: Ms. Hiruni Wimalaweera", options: { breakLine: true } },
  { text: "London Metropolitan University  ·  ESOFT Metro Campus" },
], { isTextBox: true, x: 0.6, y: 4.5, w: 7, h: 1.6, fontSize: 13, color: C.background1, margin: 0, valign: "top", paraSpaceAfter: 3 });
s.addNotes("Introduce yourself and the project in one sentence: I compared custom CNNs, pretrained networks and classical machine learning for four-class brain tumour MRI, combined them in a six-predictor ensemble, explained them with Grad-CAM and a new agreement score called EAA-IoU, and built the NeuroScan web application.");

// ---------- 2. Problem, aim and progress
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Problem, Aim and Progress Since the Interim", { placeholder: "title" });
s.addText("Problem", { isTextBox: true, x: 0.6, y: 1.45, w: 6, h: 0.4, fontFace: "Cambria", fontSize: 20, bold: true, color: C.text2, margin: 0 });
bullets(s, ["Reading MRI scans is slow and varies between radiologists.",
  "Four classes must be separated: glioma, meningioma, pituitary tumour and no tumour.",
  "Accuracy alone is not enough: clinicians need to see what the model looked at and when it is unsure."],
  { x: 0.6, y: 1.95, w: 6.0, h: 2.0 });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 4.25, w: 6.0, h: 2.35, fill: { color: C.background2 }, line: { color: C.background2 }, rectRadius: 0.08, objectName: "aim card" });
s.addText([{ text: "Aim", options: { fontFace: "Cambria", bold: true, fontSize: 20, color: C.text2, breakLine: true } },
  { text: "Compare a custom CNN, pretrained InceptionV3 and Xception, and classical classifiers under one fair protocol, combine them in a six-predictor ensemble, and explain the decisions with Grad-CAM and EAA-IoU in a clinical web application.", options: { fontSize: 15, color: C.text1 } }],
  { isTextBox: true, x: 0.85, y: 4.4, w: 5.5, h: 2.1, margin: 0, valign: "top", paraSpaceAfter: 6 });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.0, y: 1.45, w: 5.73, h: 5.15, fill: { color: "EAF5F3" }, line: { color: "EAF5F3" }, rectRadius: 0.08, objectName: "progress card" });
s.addText("Completed since the interim viva", { isTextBox: true, x: 7.3, y: 1.62, w: 5.2, h: 0.4, fontFace: "Cambria", fontSize: 18, bold: true, color: C.accent1, margin: 0 });
const done = ["Xception trained; all models retrained under one standardised pipeline",
  "Six-predictor ensemble: majority and confidence-weighted vote",
  "Grad-CAM and five more explanation methods, tested for faithfulness",
  "EAA-IoU computed for all 1,600 test images",
  "NeuroScan web application deployed, with patient records"];
done.forEach((t, i) => {
  const y = 2.22 + i * 0.84;
  s.addShape(pres.shapes.OVAL, { x: 7.3, y: y + 0.04, w: 0.36, h: 0.36, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "check " + (i + 1) });
  s.addText("✓", { isTextBox: true, x: 7.3, y: y + 0.04, w: 0.36, h: 0.36, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
  s.addText(t, { isTextBox: true, x: 7.82, y, w: 4.7, h: 0.66, fontSize: 14, color: C.text1, margin: 0, valign: "top" });
});
s.addNotes("Problem and aim in under a minute, then the progress list. If asked why the numbers differ from the interim viva (9,047 images and CNN 91.18% then; 7,200 images and CNN 90.44% now): the interim figures came from prototype notebooks that used different image sizes, normalisation, labels and splits. For the final work every model was retrained under one standardised pipeline on the current release of the Kaggle dataset and evaluated once on its official test folder, so the final numbers are the comparable ones.");

// ---------- 3. Method and dataset
pres.addSection({ title: "Method and results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method and results" });
s.addText("Method: One Fair Protocol, Six Predictors", { placeholder: "title" });
video(s, "pipeline", 0.6, 1.45, 8.0);
stat(s, 9.0, 1.45, 3.73, "7,200", "MRI slices, 4 balanced classes", C.accent1, "dataset");
stat(s, 9.0, 2.78, 3.73, "5,600 / 1,600", "training / held-out test images", C.accent2, "split");
bullets(s, ["Same loader, pixels scaled to 0 to 1, seed 42", "Official test folder used once, at the end",
  "Measured with accuracy, precision, recall, F1, confusion matrices and ROC curves"], { x: 9.0, y: 4.25, w: 3.73, h: 2.3, fontSize: 14 });
s.addText("Animation: a real test image passing through the six predictors (values from the trained models)", { isTextBox: true, x: 0.6, y: 6.05, w: 8.0, h: 0.35, fontSize: 11, italic: true, color: C.accent5, margin: 0 });
s.addNotes("Play the animation. Explain: three deep networks (custom CNN, InceptionV3 and Xception at 256 pixels) and three classical soft votes (Random Forest, Decision Tree and SVM) trained on the 256 dense-layer features of each network. Each gives a probability for every class, and the majority vote decides. In this example all six vote glioma, and the confidence-weighted ensemble is 92.0% sure. Stress fairness: one loader, one normalisation, one seed and one untouched test set for every model.");

// ---------- 4. Results
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method and results" });
s.addText("Results: The Ensemble Is the Most Accurate", { placeholder: "title" });
const labels = ["SVM on raw pixels", "InceptionV3 (frozen)", "Xception (frozen)", "SVM on CNN features", "RF on CNN features", "Custom CNN", "Confidence-weighted vote", "Six-model majority vote"];
const vals = [82.25, 86.62, 87.62, 89.69, 89.94, 90.44, 92.25, 92.50];
s.addChart(pres.charts.BAR, [{ name: "Test accuracy (%)", labels, values: vals }], {
  x: 0.6, y: 1.4, w: 7.6, h: 5.3, barDir: "bar", showTitle: true, title: "Test accuracy on 1,600 held-out images (%)",
  titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: THEME.colors.dk2, showValue: true, dataLabelPosition: "outEnd",
  dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: THEME.colors.dk1, dataLabelFormatCode: "0.00",
  chartColors: ["9AA5B8", "1E3A5F", "1E3A5F", "2A9D8F", "2A9D8F", "1E3A5F", "D98A2B", "D98A2B"],
  valAxisMinVal: 70, valAxisMaxVal: 96, valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
  catAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, catAxisLabelColor: THEME.colors.dk1, showLegend: false, barGapWidthPct: 45,
});
stat(s, 8.6, 1.45, 4.13, "92.50%", "six-model majority vote (macro F1 0.924)", C.accent3, "ensemble");
stat(s, 8.6, 2.78, 4.13, "90.44%", "best single model: custom CNN", C.accent2, "cnn");
stat(s, 8.6, 4.11, 4.13, "+7.44 pts", "SVM: raw pixels 82.25% → CNN features 89.69%", C.accent1, "features");
s.addText([{ text: "Weak class: ", options: { bold: true } }, { text: "glioma recall 77.50%; 65 of 400 gliomas were predicted as meningioma." }],
  { isTextBox: true, x: 8.6, y: 5.5, w: 4.13, h: 0.95, fontSize: 14, color: C.text1, margin: 0, valign: "top" });
s.addNotes("RQ1: the custom CNN (90.44%) beat the frozen pretrained networks (Xception 87.62%, InceptionV3 86.62%), so the hypothesis that pretrained models are better is rejected for frozen backbones. RQ2: deep features make classical classifiers much better and much faster; the SVM goes from 82.25% to 89.69%. The six-model majority vote is the best system at 92.50% (confidence-weighted 92.25%). When all six agree (72% of images) the vote is right 98.44% of the time. Glioma is the hardest class.");

// ---------- 5. What explainability revealed
pres.addSection({ title: "Explainable AI" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Explainable AI" });
s.addText("What Explainability Revealed", { placeholder: "title" });
s.addImage({ path: path.join(V, "img", "gradcam_row.png"), x: 0.6, y: 1.4, w: 7.0, h: 7.0 * 445 / 1582, altText: "Grad-CAM of the three networks for a glioma" });
s.addText("Correct glioma: the CNN's strongest spot sits on the skull, the pretrained networks cover the lesion", { isTextBox: true, x: 0.6, y: 3.42, w: 7.0, h: 0.32, fontSize: 11, italic: true, color: C.accent5, margin: 0 });
s.addImage({ path: path.join(V, "img", "shortcut.png"), x: 0.6, y: 3.9, w: 7.0, h: 7.0 * 807 / 2191, altText: "Image size by class and accuracy with parts of the image hidden" });
s.addText("Left: image size differs by class. Right: accuracy with only the head or only the background visible", { isTextBox: true, x: 0.6, y: 6.5, w: 7.0, h: 0.32, fontSize: 11, italic: true, color: C.accent5, margin: 0 });
stat(s, 8.0, 1.45, 4.73, "78.38%", "accuracy from simple image statistics alone (size, background)", C.accent4, "metadata");
stat(s, 8.0, 2.78, 4.73, "336 (21%)", "test images that duplicate a training image", C.accent3, "duplicates");
bullets(s, ["Heatmaps showed the CNN often looking at the skull and image border, not the tumour.",
  "Cause: the classes come from different source collections, so the background carries a class cue.",
  "Accuracy alone could not show this; the explanations did."], { x: 8.0, y: 4.25, w: 4.73, h: 2.5, fontSize: 14 });
s.addNotes("This is the key research finding. Explanations are treated as evidence to test, not decoration. The CNN placed much of its attention outside the brain. Follow-up checks found why: image size and background differ between the source collections, so simple statistics predict the class with 78.38% accuracy, and 21% of the test images duplicate training images, which inflates every accuracy figure on this dataset.");

// ---------- 6. Explainable AI: how Grad-CAM works
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Explainable AI" });
s.addText("Explainable AI: How Grad-CAM Works", { placeholder: "title" });
video(s, "gradcam", 0.6, 1.45, 8.0);
s.addText("Animation: Xception explaining its glioma prediction for a real test image", { isTextBox: true, x: 0.6, y: 6.05, w: 8.0, h: 0.35, fontSize: 11, italic: true, color: C.accent5, margin: 0 });
const steps = [["1", "Run the image through the network"], ["2", "Take the last convolutional layer: coarse maps of where features fire"],
  ["3", "Weight each map by the gradient of the class score"], ["4", "Sum, remove negatives, enlarge and overlay"]];
steps.forEach(([n, t], i) => {
  const y = 1.5 + i * 0.86;
  s.addShape(pres.shapes.OVAL, { x: 9.0, y, w: 0.46, h: 0.46, fill: { color: C.accent2 }, line: { color: C.accent2 }, objectName: "step " + n });
  s.addText(n, { isTextBox: true, x: 9.0, y, w: 0.46, h: 0.46, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
  s.addText(t, { isTextBox: true, x: 9.6, y: y - 0.04, w: 3.13, h: 0.72, fontSize: 14, color: C.text1, margin: 0, valign: "top" });
});
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.0, y: 5.05, w: 3.73, h: 1.3, fill: { color: C.background2 }, line: { color: C.background2 }, rectRadius: 0.08, objectName: "methods card" });
s.addText([{ text: "Also used: ", options: { bold: true } }, { text: "Grad-CAM++, HiResCAM, occlusion, LIME and SHAP. Maps were tested with deletion and insertion curves and a weight-randomisation sanity check." }],
  { isTextBox: true, x: 9.2, y: 5.15, w: 3.35, h: 1.15, fontSize: 13, color: C.text1, margin: 0, valign: "top" });
s.addNotes("Play the animation and talk through the four steps. Grad-CAM uses the last convolutional layer because it still knows where features are. It measures how much each feature map raised the glioma score (the gradient), weights the maps, adds them, keeps only the positive part and enlarges the result to the image size. Red means most influence. Grad-CAM shows where the model looked, not where the tumour is. All maps were more faithful than random maps and changed when the weights were randomised, so they really depend on what the model learned.");

// ---------- 7. EAA-IoU
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Explainable AI" });
s.addText("EAA-IoU: Do the Three Networks Agree?", { placeholder: "title" });
video(s, "eaa", 0.6, 1.45, 8.0);
s.addText("Animation: real heatmaps, masks and IoU values for one correct and one misclassified test image", { isTextBox: true, x: 0.6, y: 6.05, w: 8.0, h: 0.35, fontSize: 11, italic: true, color: C.accent5, margin: 0 });
stat(s, 9.0, 1.45, 3.73, "0.103 vs 0.047", "mean EAA-IoU: correct vs misclassified", C.accent1, "eaa means");
stat(s, 9.0, 2.78, 3.73, "AUROC 0.75", "low EAA-IoU as an error detector", C.accent2, "eaa auroc");
stat(s, 9.0, 4.11, 3.73, "82% of errors", "caught by the alert (EAA-IoU below 0.10)", C.accent4, "eaa alert");
s.addText("Honest limit: ensemble confidence detects errors better (AUROC 0.91), so EAA-IoU is a second, visual safety check.",
  { isTextBox: true, x: 9.0, y: 5.42, w: 3.73, h: 1.05, fontSize: 13, color: C.text1, margin: 0, valign: "top" });
s.addNotes("My new contribution. Binarise each network's Grad-CAM at 0.5, compute the overlap (IoU) of each pair, and average the three: that is EAA-IoU. It needs no tumour outlines, so it works on any new scan. Correct images have about twice the agreement of wrong ones (0.1029 vs 0.0471), and low agreement detects errors with AUROC 0.7525. An alert below 0.10 flags about half the scans and contains 82.26% of all errors. Be honest: ensemble confidence is stronger (0.9127), so EAA-IoU complements it; it also tells the clinician the networks are looking at different places.");

// ---------- 8. NeuroScan
pres.addSection({ title: "System" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "System" });
s.addText("NeuroScan: The Clinical Web Application", { placeholder: "title" });
video(s, "neuroscan", 0.6, 1.45, 8.0);
s.addText("Animation: the real NeuroScan site running the trained models", { isTextBox: true, x: 0.6, y: 6.05, w: 8.0, h: 0.35, fontSize: 11, italic: true, color: C.accent5, margin: 0 });
const stack = [["React", "front end"], ["FastAPI", "back end"], ["Docker", "on Railway"]];
stack.forEach(([a, b], i) => {
  const x = 9.0 + i * 1.27;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.45, w: 1.17, h: 0.95, fill: { color: C.accent2 }, line: { color: C.accent2 }, rectRadius: 0.08, objectName: a + " chip" });
  s.addText([{ text: a, options: { bold: true, fontSize: 14, breakLine: true } }, { text: b, options: { fontSize: 11 } }],
    { isTextBox: true, x, y: 1.45, w: 1.17, h: 0.95, color: C.background1, align: "center", valign: "middle", margin: 0 });
});
bullets(s, ["Prediction, confidence and the six votes", "Grad-CAM per network and a consensus map",
  "EAA-IoU alert sends doubtful scans to a radiologist", "Patient records: scan history and radiologist review",
  "Five demo patients (fictitious, Sinhala names)"], { x: 9.0, y: 2.7, w: 3.73, h: 3.3, fontSize: 14 });
s.addText("Live demo: open Chaminda Rathnayake's record", { isTextBox: true, x: 9.0, y: 6.05, w: 3.73, h: 0.4, fontSize: 13, bold: true, color: C.accent1, margin: 0 });
s.addNotes("Play the animation, then switch to the live site if time allows. Demo path: Diagnose page (upload a scan, show the votes and heatmaps), then Patients, then Chaminda Rathnayake: his latest scan is flagged (EAA-IoU 0.00, review pending). Fill in the radiologist review to show the workflow. Point out that the demo patients are fictitious and the images come from the public test set, and that a real deployment would need logins, encryption, consent and compliance with Sri Lanka's Personal Data Protection Act.");

// ---------- 9. Conclusions
pres.addSection({ title: "Conclusion" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusion" });
s.addText("Conclusions, Limitations and Future Work", { placeholder: "title" });
const cols = [
  ["Answers", C.accent1, ["RQ1: the custom CNN beat the frozen pretrained networks (90.44%)", "RQ2: deep features and the ensemble work best (92.50%)",
    "RQ3: explanations are faithful but differ between models, and exposed a background cue", "RQ4: low EAA-IoU signals errors (AUROC 0.75)"]],
  ["Limitations", C.accent3, ["One public dataset of 2D slices, no patient IDs", "Background cue and duplicate test images inflate accuracy",
    "No pixel-level tumour masks", "No clinician evaluation yet"]],
  ["Future work", C.accent2, ["Clinician validation study of NeuroScan", "Remove the background cue: cropping, augmentation, fine-tuning (report Chapter 6)",
    "Datasets with tumour masks; 3D multi-sequence MRI", "Security and data-protection review"]],
];
cols.forEach(([h, col, items], i) => {
  const x = 0.6 + i * 4.1;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.45, w: 3.9, h: 4.05, fill: { color: C.background2 }, line: { color: C.background2 }, rectRadius: 0.08, objectName: h + " card" });
  s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 1.65, w: 0.42, h: 0.42, fill: { color: col }, line: { color: col }, objectName: h + " dot" });
  s.addText(h, { isTextBox: true, x: x + 0.8, y: 1.62, w: 2.9, h: 0.48, fontFace: "Cambria", fontSize: 20, bold: true, color: C.text2, margin: 0, valign: "middle" });
  bullets(s, items, { x: x + 0.25, y: 2.35, w: 3.45, h: 3.05, fontSize: 14 });
});
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.75, w: 12.1, h: 0.95, fill: { color: C.text2 }, line: { color: C.text2 }, rectRadius: 0.08, objectName: "main message" });
s.addText([{ text: "Main message: ", options: { bold: true, color: C.accent1 } }, { text: "a fair comparison, an ensemble that beats every single model, and explanations that found a problem accuracy alone could not show." }],
  { isTextBox: true, x: 0.9, y: 5.75, w: 11.5, h: 0.95, fontSize: 16, color: C.background1, margin: 0, valign: "middle" });
s.addNotes("Answer each research question in one line. Then be honest about limitations: one public dataset of 2D slices, a background cue and 21% duplicate test images that inflate accuracy on this dataset, no tumour masks, and no clinician evaluation. Future work: a clinician validation study of NeuroScan, removing the background cue (the report's Chapter 6 explores cropping, augmentation and fine-tuning), datasets with tumour masks, 3D multi-sequence MRI, and a security and data-protection review before any real use.");

// ---------- 10. Summary
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Conclusion" });
s.addText("Summary", { isTextBox: true, x: 0.6, y: 0.7, w: 6, h: 0.7, fontFace: "Cambria", fontSize: 34, bold: true, color: C.background1, margin: 0 });
const take = [["92.50%", "A fair comparison of three model families; the six-predictor ensemble is the most accurate"],
  ["XAI", "Explanations exposed a dataset shortcut that accuracy could not show"],
  ["EAA-IoU", "A new, annotation-free agreement signal, built into the NeuroScan app"]];
take.forEach(([big, t], i) => {
  const y = 1.75 + i * 1.3;
  s.addText(big, { isTextBox: true, x: 0.6, y, w: 2.6, h: 0.9, fontFace: "Cambria", fontSize: 30, bold: true, color: C.accent1, margin: 0, valign: "middle" });
  s.addText(t, { isTextBox: true, x: 3.3, y, w: 9.4, h: 0.9, fontSize: 18, color: C.background1, margin: 0, valign: "middle" });
});
s.addText("Thank you.  Questions and discussion.", { isTextBox: true, x: 0.6, y: 6.1, w: 12, h: 0.6, fontFace: "Cambria", fontSize: 24, bold: true, color: C.accent1, margin: 0 });
s.addNotes("Close with the three takeaways and invite questions. Have the live NeuroScan site and the code folder ready.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT);
})();
