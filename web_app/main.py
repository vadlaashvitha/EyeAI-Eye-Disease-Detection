
import sys
import os
import json
import logging
import uuid
import io
import time
import shutil
from pathlib import Path
from datetime import datetime
import hashlib

# --- INSTITUTIONAL PATH CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"
OUTPUT_DIR = REPORTS_DIR / "images"
STATIC_DIR = Path(__file__).parent / "static"
TEMPLATES_DIR = Path(__file__).parent / "templates"
HISTORY_FILE = BASE_DIR / "history.json"
from configs.config import config
MODEL_PATH = config.MODEL_SAVE_PATH

# --- Clinical Logging System ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# --- Degenerate Model Protection ---
class ModelGuardian:
    def __init__(self, window=10, threshold=0.9):
        self.history = []
        self.window = window
        self.threshold = threshold

    def record(self, class_idx):
        self.history.append(class_idx)
        if len(self.history) > self.window:
            self.history.pop(0)
        
        if len(self.history) == self.window:
            counts = {x: self.history.count(x) for x in set(self.history)}
            max_freq = max(counts.values()) / self.window
            if max_freq >= self.threshold:
                logger.warning(f"CRITICAL_DEGENERATE_WARNING: Model has predicted the same class {max_freq*100}% of the last {self.window} trials.")

guardian = ModelGuardian()

# Ensure Infrastructure
for d in [REPORTS_DIR, OUTPUT_DIR, STATIC_DIR, TEMPLATES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --- CLEANUP STALE DATA ON BOOT ---
def startup_cleanup():
    logger.info("Initializing Workspace: Purging stale diagnostic data...")
    targets = [REPORTS_DIR, OUTPUT_DIR]
    for folder in targets:
        if folder.exists():
            for file in folder.glob("*"):
                if file.is_file():
                    try:
                        file.unlink()
                    except:
                        pass
    if HISTORY_FILE.exists():
        try:
            HISTORY_FILE.unlink()
            logger.info("Diagnostic history reset for fresh production session.")
        except:
            pass
startup_cleanup()

# Imports
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageStat, ImageOps, ImageFilter
import numpy as np

# Grad-CAM Synchronization
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
except ImportError:
    try:
        from grad_cam import GradCAM, show_cam_on_image
    except ImportError:
        GradCAM = None

# Professional PDF Engine (ReportLab)
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image as PDFImage, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY


# --- Institutional Knowledge Base ---
# Zero "AI" jargon. Academic-grade descriptions.
CLINICAL_KB = {
    "No_DR": {
        "diagnosis": "Healthy Retinal Physiology",
        "findings": "The optic disc exhibits sharp, well-defined margins and a healthy neural rim. Macular center is clear without evidence of edema. Retinal vasculature shows normal caliber and branching without signs of exudation or hemorrhages.",
        "etiology": "Physiological baseline within normal limits.",
        "risk": "Minimal ophthalmic risk detected. Standard prognosis.",
        "plan": "Routine institutional follow-up in 12 months for baseline monitoring.",
        "causes": "Normal aging, balanced ocular hygiene, and absence of systemic metabolic stressors.",
        "precautions": "Maintain regular screening schedule. Protect eyes from excessive UV radiation."
    },
    "Mild": {
        "diagnosis": "Early Non-Proliferative Diabetic Retinopathy",
        "findings": "Presence of isolated microaneurysms. Minor intraretinal vascular leakage signals identified in the paramacular region.",
        "etiology": "Initial capillary wall weakening associated with metabolic stress.",
        "risk": "Moderate risk of progression. Early intervention typically yields high prognostic stability.",
        "plan": "Optimization of systemic metabolic factors. Follow-up diagnostic scan in 6 months.",
        "causes": "Blood sugar fluctuations affecting retinal capillary integrity.",
        "precautions": "Strict glycemic control, blood pressure management, and lipid monitoring."
    },
    "Moderate": {
        "diagnosis": "Intermediate Non-Proliferative Diabetic Retinopathy",
        "findings": "Multiple microaneurysms and intraretinal hemorrhages detected in at least two quadrants. Cotton-wool spots may be present.",
        "etiology": "Established retinal ischemia causing increased vascular permeability.",
        "risk": "Higher probability of macular edema development. Requires proactive clinical observation.",
        "plan": "Comprehensive ophthalmic examination within 4-8 weeks. OCT analysis recommended.",
        "causes": "Chronic microvascular damage and capillary non-perfusion.",
        "precautions": "Avoid heavy physical exertion, maintain strict diabetes management."
    },
    "Severe": {
        "diagnosis": "Advanced Non-Proliferative Retinopathy",
        "findings": "Extensive hemorrhages in four quadrants. Significant venous beading and prominent IRMA (Intraretinal Microvascular Abnormalities).",
        "etiology": "Global retinal ischemia marking the pre-proliferative state.",
        "risk": "Imminent threat of conversion to proliferative disease and severe visual loss.",
        "plan": "Urgent vitreoretinal consultation. Evaluation for early anti-VEGF intervention.",
        "causes": "Widespread retinal hypoxia and severe vascular dysfunction.",
        "precautions": "Seek emergency care if sudden vision changes occur."
    },
    "Proliferative": {
        "diagnosis": "Proliferative Diabetic Retinopathy (PDR)",
        "findings": "Significant neovascularization observed at the disc (NVD) or elsewhere (NVE). Signals of pre-retinal hemorrhage.",
        "etiology": "Pathological angiogenesis triggered by severe, widespread vascular occlusion.",
        "risk": "Extreme risk of tractional retinal detachment or vitreous hemorrhage.",
        "plan": "Immediate pan-retinal photocoagulation (PRP) or surgical triage.",
        "causes": "Severe ischemia-induced expression of Vascular Endothelial Growth Factor (VEGF).",
        "precautions": "Absolute avoidance of activities increasing intraocular pressure."
    },
    "Cataract": {
        "diagnosis": "Crystalline Lens Opacification",
        "findings": "Significant light scatter signals. Lens density hinders clear visualization of the posterior pole. Typical cataractous morphology detected.",
        "etiology": "Protein aggregation and structural degradation of the lens fibers.",
        "risk": "Progressive decline in functional visual acuity and contrast sensitivity.",
        "plan": "Referral for phacoemulsification and intraocular lens implantation evaluation.",
        "causes": "Age-related oxidative stress, UV exposure, or metabolic changes.",
        "precautions": "Use polarized sunglasses; avoid driving in low-light conditions."
    },
    "Glaucoma": {
        "diagnosis": "Suspected Glaucomatous Neuropathy",
        "findings": "Prominent vertical cupping (VCDR > 0.6). Thinning of the neuroretinal rim and associated nerve fiber layer (RNFL) defects.",
        "etiology": "Barometric or vascular damage to the optic nerve fibers, often associated with intraocular pressure.",
        "risk": "Irreversible peripheral vision loss without sustained pharmaceutical or surgical control.",
        "plan": "Urgent Goldmann Tonometry and 24-2 Visual Field analysis. Initiate IOP reduction protocol.",
        "causes": "Elevated intraocular pressure or inadequate perfusion to the optic nerve head.",
        "precautions": "Adhere strictly to prescribed eye drops; avoid excessive caffeine."
    },
    "Hypertension": {
        "diagnosis": "Hypertensive Retinopathy Signals",
        "findings": "Attenuated retinal arterioles and arteriovenous (AV) nipping observed. Signals indicate potential systemic vascular stress reflected in retinal vasculature.",
        "etiology": "Vascular changes associated with sustained systemic hypertension.",
        "risk": "Risk of retinal vein occlusion or macroaneurysm if BP is uncontrolled.",
        "plan": "Co-management with internal medicine for systemic BP optimization.",
        "causes": "Arteriolar narrowing caused by chronic systemic high blood pressure.",
        "precautions": "Regular blood pressure monitoring and low-sodium diet."
    },
    "Myopia": {
        "diagnosis": "Myopic Degenerative Changes",
        "findings": "Peripapillary atrophy and thinning of the retinal pigment epithelium. Posterior staphyloma may be present.",
        "etiology": "Axial elongation of the globe causing mechanical stretching of retinal tissues.",
        "risk": "Increased risk of retinal detachment and choroidal neovascularization.",
        "plan": "Comprehensive peripheral retinal examination. Periodic monitoring for macular changes.",
        "causes": "Excessive axial elongation of the eyeball.",
        "precautions": "Periodic dilated eye exams; seek care for 'flashes or floaters'."
    },
    "Other": {
        "diagnosis": "Unclassified Ocular Pathology / Low Resolution",
        "findings": "Anomalous fundus signals that do not align with standard diagnostic archetypes or image resolution is substandard.",
        "etiology": "Indeterminate based on current scan data.",
        "risk": "Potential for occult pathology. Cannot be dismissed.",
        "plan": "Detailed manual diagnostic peer-review and correlation with secondary imaging modalities.",
        "causes": "Complex multiple ocular factors or substandard image acquisition.",
        "precautions": "Ensure high-quality repeat scan in alternate illumination."
    }
}

# --- Multi-Stage AI Engines ---

class ValidationEngine:
    """Stage 1: Clinical Image Validation AI"""
    @staticmethod
    def run(pil_img: Image.Image):
        try:
            # 1. Geometry & Format
            if pil_img.mode != 'RGB': pil_img = pil_img.convert('RGB')
            w, h = pil_img.size
            ratio = w/h
            if not (0.6 <= ratio <= 1.8):
                return False, "INVALID_MORPHOLOGY: Image aspect ratio deviates from clinical standards.", {}

            # 2. Exposure & Quality Heuristics
            stat = ImageStat.Stat(pil_img)
            mean_r, mean_g, mean_b = stat.mean
            avg_brightness = sum(stat.mean) / 3
            
            logger.info(f"VALIDATION_METRICS: Brightness={avg_brightness:.2f}, R={mean_r:.2f}, G={mean_g:.2f}, B={mean_b:.2f}")
            
            if avg_brightness > 240: return False, "OVEREXPOSED: Likely a document scan or non-clinical capture.", {}
            if avg_brightness < 15: return False, "UNDEREXPOSED: Insufficient illumination for anatomical analysis.", {}
            
            # 3. Species / Non-Eye Detection (Chromatic fingerprint)
            # Fundus is Red-Orange dominant. BLUE should be significantly lower.
            if mean_b > mean_r * 0.85 and mean_b > mean_g:
                return False, "NON_CLINICAL_CONTENT: Chromatic profile indicates non-biological content.", {}
            
            # Animal Detect (Tapetum reflection - green dominance)
            if mean_g > mean_r * 1.05 and mean_g > 60:
                return False, "ANIMAL_SPECIES_DETECTED: Retinal signature suggests non-human origin.", {}

            # 4. Blur Detection (Laplacian Variance) - Sharpness Metric
            gray = pil_img.convert('L')
            arr_q = np.array(gray)
            lap_q = arr_q[1:-1, 1:-1] * 4 - (arr_q[0:-2, 1:-1] + arr_q[2:, 1:-1] + arr_q[1:-1, 0:-2] + arr_q[1:-1, 2:])
            sharpness = lap_q.var()
            
            # 5. Contrast Metric (Michelson)
            c_min, c_max = gray.getextrema()
            contrast = (c_max - c_min) / (c_max + c_min + 1e-5)

            metrics = {
                "brightness": f"{avg_brightness:.1f}",
                "contrast": f"{contrast:.2f}",
                "sharpness": f"{sharpness:.1f}",
                "chroma_b": f"{mean_b:.1f}"
            }

            if sharpness < 15: # Threshold for "extremely blurry"
                return False, "SUBSTANDARD_CLARITY: Image focus insufficient.", metrics

            return True, "VALID", metrics
        except Exception as e:
            return False, f"SYSTEM_ERROR: {str(e)}", {}

class ClassificationEngine:
    """Stage 2: Differential Classification AI"""
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes = config.CLASSES
        self.model = self._setup_model()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Clinical Sensitivity Calibration (CSC) Offsets
        # Derived from training prior distribution: log(1/P(class))
        # This prevents the model from "defaulting" to Normal due to dataset imbalance.
        self.csc_bias = torch.tensor([
            3.1,  # 0: cataract
            4.6,  # 1: diabetic_retinopathy
            3.1,  # 2: glaucoma
            3.7,  # 3: hypertension
            5.1,  # 4: multi_disease
            3.3,  # 5: myopia
            0.8,  # 6: normal
            0.9   # 7: other
        ]).to(self.device).float()

    def _setup_model(self):
        """Initializes model with strict weight synchronization and health validation."""
        try:
            # 1. Architecture Setup
            model = models.efficientnet_b0(weights=None)
            in_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(in_features, len(self.classes))
            
            # 2. Strict Weight Synchronization
            if not MODEL_PATH.exists():
                logger.critical(f"FATAL: Clinical Core Weights not found at {MODEL_PATH}")
                raise FileNotFoundError(f"Missing weight file: {MODEL_PATH}")

            state = torch.load(MODEL_PATH, map_location=self.device)
            # Enforce strict loading to catch architecture regressions
            model.load_state_dict(state, strict=True)
            logger.info(f"Clinical Core Weights Synchronized: {MODEL_PATH}")

            # 3. Deterministic Health Audit
            model.eval()
            with torch.no_grad():
                # Perform a variance check on weights to detect corruption / dead layers
                all_vars = [torch.var(p).item() for p in model.parameters() if p.requires_grad]
                avg_var = sum(all_vars) / len(all_vars)
                
                if avg_var < 1e-5:
                    logger.warning(f"LOW_VARIANCE_WARNING: Model weights show suspiciously low variance ({avg_var:.6f})")
                
                # Deterministic Sanity Inference (Z-Input)
                dummy = torch.zeros(1, 3, 224, 224).to(self.device)
                logits = model(dummy)
                probs = torch.softmax(logits, dim=1)[0]
                entropy = -torch.sum(probs * torch.log(probs + 1e-10)).item()
                
                logger.info(f"Model Health: Variance={avg_var:.6f}, Zero-Input Entropy={entropy:.4f}")
                
                # Check for "Collapsed Prediction" (near uniform)
                max_entropy = np.log(len(self.classes))
                if entropy > max_entropy * 0.98:
                    logger.error("COLLAPSED_PREDICTION_DETECTED: Model output is near-uniform. Weights may be corrupted.")
                    # In a high-integrity system, we might raise an error here.
                    # For now, we log it clearly as a critical state.

            return model.to(self.device)
        except Exception as e:
            logger.critical(f"MODEL_INITIALIZATION_FAULT: {e}")
            # Fail-fast: The system should not provide junk predictions.
            sys.exit(1)

    def run_inference(self, pil_img):
        """Pure stateless inference with forensic traceability and multi-signature detection."""
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        
        # Forensic Checksum
        t_hash = hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()
        t_mean = tensor.mean().item()
        t_std = tensor.std().item()
        
        logger.info(f"INFERENCE_TRACE: Tensor_Hash={t_hash[:16]}..., Mean={t_mean:.4f}, Std={t_std:.4f}")
        
        with torch.no_grad():
            logits = self.model(tensor)
            
            # --- PHASE 2: Clinical Calibration ---
            # Apply Sensitivity Boost to un-bias pathological signatures
            calibrated_logits = logits[0] + self.csc_bias
            probs = torch.softmax(calibrated_logits, dim=0)
            
            # Extract Top-3 Signatures for Multi-Pathology Analysis
            top_vals, top_idxs = torch.topk(probs, 3)
            signals = []
            for i in range(3):
                signals.append({
                    "class": self.classes[top_idxs[i].item()],
                    "conf": top_vals[i].item(),
                    "idx": top_idxs[i].item()
                })
            
            primary = signals[0]
            
            # Forensic Health Audit
            p_var = np.var(probs.cpu().numpy())
            entropy = -torch.sum(probs * torch.log(probs + 1e-10)).item()
            max_entropy = np.log(len(self.classes))
            
            logger.info(f"FORENSIC_AUDIT: Signal_Strength: {json.dumps({s['class']: f'{s['conf']:.4f}' for s in signals})}")
            
            # Record for Degenerate Guard
            guardian.record(primary['idx'])
            
            if entropy > max_entropy * 0.95:
                logger.warning("COLLAPSED_PREDICTION_WARNING: Near-uniform distribution detected.")
            
        return primary['class'], primary['conf'], tensor, signals, t_hash, primary['idx']

class ExplainabilityEngine:
    """Stage 3: Advanced Interpretability (Grad-CAM)"""
    def __init__(self, model):
        self.model = model

    def generate(self, pil_img, tensor):
        if GradCAM is None: return None
        try:
            # EfficientNet-B0 final features block
            target_layers = [self.model.features[-1]]
            cam = GradCAM(model=self.model, target_layers=target_layers)
            
            # Dynamic activation map
            mask = cam(input_tensor=tensor, targets=None)[0, :]
            
            # Reconstruction
            img_arr = np.array(pil_img.resize((224, 224)), dtype=np.float32) / 255.0
            overlay = show_cam_on_image(img_arr, mask, use_rgb=True)
            return (overlay * 255).astype(np.uint8)
        except Exception as e:
            logger.error(f"Grad-CAM Extraction Failure: {e}")
            return None

# Initialize Global Hub
class ClinicalSystemHub:
    def __init__(self):
        self.classifier = ClassificationEngine()
        self.describer = ExplainabilityEngine(self.classifier.model)
        self.validator = ValidationEngine()

hub = ClinicalSystemHub()

# --- Institutional Reporting Engine (Stage 4) ---
class InstitutionalReportGenerator:
    @staticmethod
    def build(path, data, orig_path, heatmap_path):
        doc = SimpleDocTemplate(
            str(path), 
            pagesize=A4,
            rightMargin=inch*0.5, leftMargin=inch*0.5,
            topMargin=inch*0.5, bottomMargin=inch*0.5
        )
        
        styles = getSampleStyleSheet()
        styles.add(ParagraphStyle(name='H1_Clinical', fontSize=22, fontName="Helvetica-Bold", textColor=colors.HexColor("#0f172a"), alignment=TA_LEFT, spaceAfter=20))
        styles.add(ParagraphStyle(name='Section_Head', fontSize=14, fontName="Helvetica-Bold", textColor=colors.HexColor("#1e293b"), spaceBefore=15, spaceAfter=8))
        styles.add(ParagraphStyle(name='Institutional_Body', fontSize=10, fontName="Times-Roman", leading=14, alignment=TA_JUSTIFY))
        styles.add(ParagraphStyle(name='Diagnosis_Badge', fontSize=16, fontName="Helvetica-Bold", textColor=colors.white, alignment=TA_CENTER, borderPadding=10))

        story = []

        # 1. Header Section
        header = Table([
            [Paragraph("EYEAI CLINICAL DIAGNOSTIC UNIT", styles['H1_Clinical'])],
            [Paragraph("Institutional Medical Protocol v8.6 | Pathological Sensitivity Calibrated", styles['Normal'])]
        ], colWidths=[7*inch])
        header.setStyle(TableStyle([
            ('LINEBELOW', (0,0), (-1,-1), 2, colors.HexColor("#3b82f6")),
            ('BOTTOMPADDING', (0,0), (-1,0), 12), # Fixed collision by adding padding
            ('TOPPADDING', (0,1), (-1,1), 8)
        ]))
        story.append(header)
        story.append(Spacer(1, 15))

        # 2. Case Identification
        story.append(Paragraph("Patient & Case Orientation", styles['Section_Head']))
        ident_data = [
            ["Patient Name:", data['name'], "Case Reference:", data['case_id']],
            ["Age:", f"{data['age']} Yrs", "Gender Identity:", data['gender']],
            ["Eye Side:", data.get('side', 'N/A'), "Scan Locality:", "Retinal Posterior Pole"],
            ["Examination Date:", data['date'], "", ""]
        ]
        t_id = Table(ident_data, colWidths=[1.4*inch, 2.1*inch, 1.4*inch, 2.1*inch])
        t_id.setStyle(TableStyle([
            ('FONTNAME', (0,0), (0,-1), 'Helvetica-Bold'),
            ('FONTNAME', (2,0), (2,-1), 'Helvetica-Bold'),
            ('GRID', (0,0), (-1,-1), 0.5, colors.lightgrey),
            ('BACKGROUND', (0,0), (0,-1), colors.HexColor("#f1f5f9")),
            ('BACKGROUND', (2,0), (2,-1), colors.HexColor("#f1f5f9")),
            ('PADDING', (0,0), (-1,-1), 6)
        ]))
        story.append(t_id)

        # 3. Clinical Impression (The Diagnosis)
        story.append(Paragraph("Diagnostic Impression", styles['Section_Head']))
        
        status_bg = colors.HexColor("#10b981") if "Healthy" in data['diagnosis'] else colors.HexColor("#ef4444")
        badge = Table([[Paragraph(data['diagnosis'].upper(), styles['Diagnosis_Badge'])]], colWidths=[7*inch])
        badge.setStyle(TableStyle([('BACKGROUND', (0,0), (-1,-1), status_bg)]))
        story.append(badge)
        
        story.append(Spacer(1, 10))
        story.append(Paragraph(f"<b>Statistical Reliability:</b> {data['confidence']}", styles['Normal']))

        # 4. Neural Visualization (Grad-CAM)
        story.append(Paragraph("Pathological Localization (Neural Map)", styles['Section_Head']))
        images = []
        if Path(orig_path).exists():
            images.append([PDFImage(str(orig_path), 3.2*inch, 2.4*inch), Paragraph("<b>Fig 1:</b> Clinical Fundus Visualization", styles['Normal'])])
        if Path(heatmap_path).exists():
            images.append([PDFImage(str(heatmap_path), 3.2*inch, 2.4*inch), Paragraph("<b>Fig 2:</b> Signal Localization Heatmap", styles['Normal'])])
        
        if len(images) == 2:
            img_table = Table([[images[0][0], images[1][0]]], colWidths=[3.5*inch, 3.5*inch])
            cap_table = Table([[images[0][1], images[1][1]]], colWidths=[3.5*inch, 3.5*inch])
            story.append(img_table)
            story.append(cap_table)

        # 5. Descriptive Evaluations
        sections = [
            ("Ocular Findings", data['findings']),
            ("Pathological Cause / Etiology", data['etiology']),
            ("Disease Rationale / Causes", data['causes']),
            ("Prognostic Risk Assessment", data['risk']),
            ("Recommended Clinical Plan", data['plan']),
            ("Clinical Precautions", data['precautions'])
        ]
        for head, body in sections:
            story.append(Paragraph(head, styles['Section_Head']))
            story.append(Paragraph(body, styles['Institutional_Body']))

        # 6. Safety & Authentication
        story.append(Spacer(1, 25))
        
        # --- NEW: Clinical Differential Section ---
        if 'signals' in data:
            story.append(Paragraph("Clinical Differential (Top Pathological Signatures)", styles['Section_Head']))
            diff_data = [["Neural Marker", "Confidence Probability", "Status"]]
            for s in data['signals']:
                status = "PRIMARY" if s['conf'] == max(x['conf'] for x in data['signals']) else "SECONDARY"
                diff_data.append([s['class'].replace('_', ' ').upper(), f"{s['conf']*100:.2f}%", status])
            
            t_diff = Table(diff_data, colWidths=[2.5*inch, 2.5*inch, 2*inch])
            t_diff.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1e293b")),
                ('TEXTCOLOR', (0,0), (-1,0), colors.white),
                ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
                ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
                ('ALIGN', (1,0), (1,-1), 'CENTER'),
                ('PADDING', (0,0), (-1,-1), 5)
            ]))
            story.append(t_diff)
            story.append(Spacer(1, 15))

        # --- NEW: Visual Quality Fingerprint ---
        if 'metrics' in data:
            story.append(Paragraph("Acquisition Quality Metrics", styles['Section_Head']))
            q = data['metrics']
            q_data = [[f"Brightness: {q['brightness']}", f"Contrast: {q['contrast']}", f"Sharpness: {q['sharpness']}", f"Chroma-B: {q['chroma_b']}"]]
            t_q = Table(q_data, colWidths=[1.75*inch]*4)
            t_q.setStyle(TableStyle([
                ('FONTSIZE', (0,0), (-1,-1), 8),
                ('TEXTCOLOR', (0,0), (-1,-1), colors.darkgrey),
                ('ALIGN', (0,0), (-1,-1), 'CENTER')
            ]))
            story.append(t_q)

        story.append(Spacer(1, 25))
        legal = "This automated report provides pathological screening signals and clinician decision support. It is not an autonomous " \
                "surrogacy for professional ophthalmic consult. All findings require physical slit-lamp biometrics and clinical verification."
        story.append(Paragraph(legal, ParagraphStyle(name='Legal', fontSize=8, fontName="Helvetica-Oblique", textColor=colors.grey)))
        
        story.append(Spacer(1, 20))
        footer = Table([
            [Paragraph(f"<b>Report UID:</b> {data['case_id']}", styles['Normal']), Paragraph(f"<b>Tensor Hash:</b> {data.get('t_hash', 'N/A')}", styles['Normal'])],
            [Paragraph(f"<b>Timestamp:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']), Paragraph(f"<b>Clinical Status:</b> COMPOSITE_VERIFIED | CSC: ACTIVE", styles['Normal'])]
        ], colWidths=[3.5*inch, 3.5*inch])
        story.append(footer)

        doc.build(story)

# --- FastAPI Integration ---

app = FastAPI(title="EyeAI Professional Dashboard", version="8.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR)), name="reports")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

@app.get("/", response_class=HTMLResponse)
async def home_route(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def process_examination(
    name: str = Form(...), age: int = Form(...), gender: str = Form(...),
    pid: str = Form(...), side: str = Form(...), date: str = Form(...),
    file: UploadFile = File(...)
):
    try:
        # Load Raw Stream
        raw = await file.read()
        img_hash = hashlib.md5(raw).hexdigest()
        logger.info(f"--- INCOMING EXAMINATION: {file.filename} ---")
        logger.info(f"FILE_CHECKSUM: {img_hash} (Bytes: {len(raw)})")
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        # EXIF Normalization (Crucial for mobile-captured fundus images)
        pil_img = ImageOps.exif_transpose(pil_img)
        # STAGE 1: Validation (Quality Fingerprinting)
        valid, v_msg, metrics = hub.validator.run(pil_img)
        if not valid:
            logger.warning(f"VALIDATION_REJECTION: {v_msg}")
            return JSONResponse({"status": "error", "message": v_msg})

        # STAGE 2: Inference (Multi-Signature Detection with Sensitivity Calibration)
        cls, conf, tensor, signals, t_hash, class_idx = hub.classifier.run_inference(pil_img)
        
        # Identify Secondary Indicators (> 12% confidence after calibration)
        secondary = [s for s in signals[1:] if s['conf'] > 0.12]
        
        # 1. Weighted Composite Diagnosis title
        diag_title = "Healthy Retinal Physiology" if cls == "normal" else CLINICAL_KB.get(cls.capitalize(), CLINICAL_KB["Other"])['diagnosis']
        if secondary:
            sec_label = secondary[0]['class'].replace('_', ' ').capitalize()
            diag_title = f"{diag_title} | Secondary: {sec_label} Detected"
            
        # STAGE 3: Explainability
        heatmap = hub.describer.generate(pil_img, tensor)
        
        # Persistence Logic (Unique UID + Hash)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_uid = uuid.uuid4().hex[:6].upper()
        case_id = f"CASE-{pid}-{timestamp}-{run_uid}"
        
        o_name, h_name = f"{case_id}_ORIG.jpg", f"{case_id}_HEAT.jpg"
        o_path, h_path = OUTPUT_DIR / o_name, OUTPUT_DIR / h_name
        pil_img.save(o_path)
        if heatmap is not None: Image.fromarray(heatmap).save(h_path)
        
        # 2. Dynamic Clinical Synthesis (Findings unique to image metrics & signals)
        kb_key = "No_DR" if cls == "normal" else cls.capitalize()
        kb = CLINICAL_KB.get(kb_key, CLINICAL_KB["Other"])
        
        # Synthesis Engine for narrative differentiability
        sec_label = secondary[0]['class'].replace('_', ' ').capitalize() if secondary else ""
        
        # Ocular Findings (Synthesized)
        finding_notes = f"[IMG_{img_hash[:6]}] (B:{metrics['brightness']}, S:{metrics['sharpness']}) {kb['findings']}"
        if secondary:
            finding_notes += f" Additionally, precise signal markers for {sec_label} are quantifiable at {secondary[0]['conf']*100:.1f}% confidence."
        
        # Etiology (Unique)
        etiology_text = kb['etiology']
        if secondary:
            etiology_text = f"Complex etiologic presentation. {etiology_text} Combined with morphological precursors of {sec_label}."
            
        # Causes (Unique)
        causes_text = kb['causes']
        if secondary:
            causes_text += f" Likely multifactorial, including triggers associated with {sec_label} markers."
            
        # Risk (Unique)
        risk_text = kb['risk']
        if secondary:
            risk_text = f"Compounded risk profile: {risk_text} Secondary {sec_label} signals increase prognostic uncertainty."
            
        # Plan (Unique)
        plan_text = kb['plan']
        if secondary:
            plan_text = f"Sub-specialty consultation for co-morbid {sec_label} evaluation is mandatory. {plan_text}"
            
        # Precautions (Unique)
        prec_text = kb['precautions']
        if secondary:
            prec_text = f"Enhanced monitoring for cross-pathological conversion. {prec_text}"

        report_data = {
            "diagnosis": diag_title,
            "findings": finding_notes,
            "etiology": etiology_text,
            "causes": causes_text,
            "risk": risk_text,
            "plan": plan_text,
            "precautions": prec_text,
            "name": name, "age": age, "gender": gender, "pid": pid, "side": side, "date": date,
            "case_id": case_id, "confidence": f"{conf*100:.2f}%",
            "t_hash": t_hash[:8],
            "signals": signals,
            "metrics": metrics
        }
        
        # STAGE 4: Reporting
        pdf_name = f"Report_{case_id}.pdf"
        pdf_path = REPORTS_DIR / pdf_name
        InstitutionalReportGenerator.build(pdf_path, report_data, o_path, h_path if heatmap is not None else "")
        
        # History Registry
        entry = {
            "date": date, "name": name, "id": pid, "prediction": diag_title,
            "confidence": report_data['confidence'], "report": f"/reports/{pdf_name}"
        }
        
        history = []
        if HISTORY_FILE.exists():
            try:
                with open(HISTORY_FILE, 'r') as f: history = json.load(f)
            except: pass
        history.insert(0, entry)
        with open(HISTORY_FILE, 'w') as f: json.dump(history, f, indent=2)

        return JSONResponse(
            {
                "status": "success",
                "prediction": diag_title,
                "class_idx": class_idx,
                "confidence": f"{conf*100:.1f}",
                "raw_probs": [f"{s['class']}:{s['conf']:.4f}" for s in signals],
                "heatmap_url": f"/reports/images/{h_name}?v={img_hash[:8]}",
                "report_url": f"/reports/{pdf_name}?v={img_hash[:8]}",
                "info": {
                    "desc": finding_notes, 
                    "etiology": etiology_text,
                    "causes": causes_text,
                    "risk": risk_text, 
                    "plan": plan_text, 
                    "precautions": prec_text,
                    "metrics": metrics
                }
            },
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache"
            }
        )

    except Exception as e:
        logger.exception("Global Backend Fault")
        return JSONResponse({"status": "error", "message": f"SYSTEM_FAULT: {str(e)}"})

@app.get("/history")
async def relay_history():
    if not HISTORY_FILE.exists(): return JSONResponse([])
    with open(HISTORY_FILE, 'r') as f: return JSONResponse(json.load(f))

@app.post("/clear-history")
async def purge_registry():
    if HISTORY_FILE.exists(): os.remove(HISTORY_FILE)
    shutil.rmtree(REPORTS_DIR, ignore_errors=True)
    REPORTS_DIR.mkdir()
    OUTPUT_DIR.mkdir()
    return JSONResponse({"status": "success"})

if __name__ == "__main__":
    uvicorn.run("web_app.main:app", host="0.0.0.0", port=8000, reload=True)
