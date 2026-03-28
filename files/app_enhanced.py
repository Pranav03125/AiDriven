import warnings
import os
import traceback
import json
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename

# Import prediction function - PDF generation will be done in app
from model_enhanced import predict_ecg_enhanced

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except ImportError:
    pass

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB
app.config["UPLOAD_FOLDER"] = "temp"
app.config["HISTORY_FILE"] = "risk_history.json"

# Ensure directories exist
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


def load_history():
    """Load risk history from JSON file"""
    if os.path.exists(app.config["HISTORY_FILE"]):
        try:
            with open(app.config["HISTORY_FILE"], 'r') as f:
                return json.load(f)
        except:
            return []
    return []


def save_history(history):
    """Save risk history to JSON file"""
    with open(app.config["HISTORY_FILE"], 'w') as f:
        json.dump(history, f, indent=2)


@app.route("/")
def home():
    return render_template("index_enhanced.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        print(f"Received file: {file.filename}")

        # Enhanced prediction with all new features
        result = predict_ecg_enhanced(file)
        
        # Add timestamp and filename to result
        result["timestamp"] = datetime.now().isoformat()
        result["filename"] = secure_filename(file.filename)
        
        # Save to history
        history = load_history()
        history_entry = {
            "timestamp": result["timestamp"],
            "filename": result["filename"],
            "prediction": result["prediction"],
            "risk_score": result["risk_score"],
            "risk_tier": result["risk_tier"],
            "mean_bpm": result["pipeline_stats"]["mean_bpm"],
        }
        history.append(history_entry)
        # Keep only last 50 entries
        if len(history) > 50:
            history = history[-50:]
        save_history(history)
        
        return jsonify(result)

    except FileNotFoundError:
        return jsonify({"error": "model.pkl not found in project folder"}), 500

    except Exception as e:
        return jsonify({
            "error": "Internal Server Error",
            "message": str(e),
            "details": traceback.format_exc()
        }), 500


@app.route("/history", methods=["GET"])
def get_history():
    """Get risk analysis history"""
    history = load_history()
    return jsonify({"history": history})


@app.route("/history", methods=["DELETE"])
def clear_history():
    """Clear risk history"""
    save_history([])
    return jsonify({"message": "History cleared"})


@app.route("/export-pdf", methods=["POST"])
def export_pdf():
    """Generate and download PDF report"""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER
        
        data = request.get_json()
        
        # Create PDF in temp directory
        temp_dir = os.path.join(app.config["UPLOAD_FOLDER"], "reports")
        os.makedirs(temp_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        pdf_path = os.path.join(temp_dir, f"report_{timestamp}.pdf")
        
        doc = SimpleDocTemplate(pdf_path, pagesize=letter)
        story = []
        styles = getSampleStyleSheet()
        
        # Custom title style
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#0099cc'),
            spaceAfter=30,
            alignment=TA_CENTER
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#0099cc'),
            spaceAfter=12,
            spaceBefore=20
        )
        
        # Title
        story.append(Paragraph("CardioSense AI — Analysis Report", title_style))
        story.append(Spacer(1, 0.3*inch))
        
        # Summary section
        story.append(Paragraph("Analysis Summary", heading_style))
        
        summary_data = [
            ['Prediction:', data.get('prediction', 'N/A')],
            ['Risk Score:', f"{data.get('risk_score', 0) * 100:.1f}%"],
            ['Risk Tier:', data.get('risk_tier', 'N/A')],
            ['Filename:', data.get('filename', 'N/A')],
            ['Analysis Date:', data.get('timestamp', datetime.now().isoformat())[:19]],
        ]
        
        summary_table = Table(summary_data, colWidths=[2*inch, 4*inch])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f0f4f8')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 0.3*inch))
        
        # Pipeline Statistics
        ps = data.get('pipeline_stats', {})
        if ps:
            story.append(Paragraph("Signal Statistics", heading_style))
            
            stats_data = [
                ['Duration:', f"{ps.get('total_duration_sec', 0):.1f} seconds"],
                ['Sampling Rate:', f"{ps.get('sampling_rate_hz', 0)} Hz"],
                ['R-Peaks Detected:', str(ps.get('r_peak_count', 0))],
                ['Mean Heart Rate:', f"{ps.get('mean_bpm', 0):.1f} BPM"],
                ['HR Range:', f"{ps.get('min_bpm', 0):.1f} - {ps.get('max_bpm', 0):.1f} BPM"],
                ['Mean RR Interval:', f"{ps.get('rr_mean_ms', 0):.1f} ms"],
                ['Windows Processed:', str(ps.get('windows_processed', 0))],
            ]
            
            stats_table = Table(stats_data, colWidths=[2.5*inch, 3.5*inch])
            stats_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f0f4f8')),
                ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ]))
            story.append(stats_table)
            story.append(Spacer(1, 0.3*inch))
        
        # HRV Features
        features = data.get('features', {})
        if features:
            story.append(Paragraph("HRV Features", heading_style))
            
            feature_data = [['Feature', 'Value']]
            for key, value in features.items():
                feature_data.append([key, f"{value:.4f}" if isinstance(value, (int, float)) else str(value)])
            
            feature_table = Table(feature_data, colWidths=[3*inch, 3*inch])
            feature_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0099cc')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f7fafc')]),
            ]))
            story.append(feature_table)
            story.append(Spacer(1, 0.3*inch))
        
        # Frequency Domain (if available)
        freq_data = data.get('frequency_data', {})
        if freq_data:
            story.append(Paragraph("Frequency Domain Analysis", heading_style))
            
            freq_table_data = [
                ['Metric', 'Value'],
                ['LF Power', f"{freq_data.get('LF_power', 0):.2f} ms²"],
                ['HF Power', f"{freq_data.get('HF_power', 0):.2f} ms²"],
                ['LF/HF Ratio', f"{freq_data.get('LF_HF_ratio', 0):.2f}"],
            ]
            
            freq_table = Table(freq_table_data, colWidths=[3*inch, 3*inch])
            freq_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0099cc')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ]))
            story.append(freq_table)
        
        # Build PDF
        doc.build(story)
        
        return send_file(
            pdf_path,
            as_attachment=True,
            download_name=f"CardioSense_Report_{timestamp}.pdf",
            mimetype='application/pdf'
        )
        
    except ImportError:
        return jsonify({
            "error": "PDF generation requires reportlab",
            "message": "Install with: pip install reportlab"
        }), 500
    except Exception as e:
        print(f"PDF generation error: {str(e)}")
        print(traceback.format_exc())
        return jsonify({
            "error": "PDF generation failed",
            "message": str(e),
            "details": traceback.format_exc()
        }), 500


if __name__ == "__main__":
    app.run(debug=True)