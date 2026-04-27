"""
report_generator.py – Generate PDF reports from session data.
"""
import csv
import logging
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

# Correction de l'import
from modules.session_manager import SessionManager

logger = logging.getLogger('ReportGenerator')

# Try to import ReportLab
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm, mm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, 
                                   TableStyle, PageBreak, Image)
    from reportlab.pdfgen import canvas
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False
    logger.warning("ReportLab not installed – PDF generation disabled")


class ReportGenerator:
    """Generate PDF reports from session data"""
    
    def __init__(self, output_dir: str = "reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Correction : import correct du SessionManager
        self.session_manager = SessionManager()
        
        logger.info(f"ReportGenerator initialized (ReportLab: {REPORTLAB_AVAILABLE})")
    
    def generate(self, session_id: str) -> Optional[str]:
        """
        Generate PDF report for a session
        
        Args:
            session_id: Session identifier
            
        Returns:
            Path to generated PDF or None if failed
        """
        if not REPORTLAB_AVAILABLE:
            logger.error("ReportLab not installed. Cannot generate PDF.")
            return None
        
        # Load session data
        session_data = self.session_manager.load(session_id)
        if not session_data or not session_data.get("rows"):
            logger.error(f"No data found for session {session_id}")
            return None
        
        # Generate PDF
        pdf_path = self.output_dir / f"report_{session_id}.pdf"
        
        try:
            doc = SimpleDocTemplate(
                str(pdf_path),
                pagesize=A4,
                topMargin=2*cm,
                bottomMargin=2*cm,
                leftMargin=2*cm,
                rightMargin=2*cm
            )
            
            story = []
            styles = getSampleStyleSheet()
            
            # Title
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=24,
                textColor=colors.HexColor('#2C3E50'),
                alignment=1,  # Center
                spaceAfter=30
            )
            
            title = Paragraph(f"Ergonomic Assessment Report", title_style)
            story.append(title)
            story.append(Spacer(1, 12))
            
            # Session info
            subtitle = Paragraph(f"Session ID: {session_id}", styles['Heading2'])
            story.append(subtitle)
            
            date_info = Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 
                                styles['Normal'])
            story.append(date_info)
            story.append(Spacer(1, 20))
            
            # Statistics section
            stats = self.session_manager.compute_stats(session_id)
            if stats:
                story.append(Paragraph("Statistics Summary", styles['Heading2']))
                story.append(Spacer(1, 10))
                
                # Create stats table
                stats_data = [
                    ["Metric", "Value"],
                    ["Total Frames", str(stats.get("frame_count", 0))],
                    ["Average RULA", str(stats.get("avg_rula", "N/A")) if "avg_rula" in stats else "N/A"],
                    ["Average REBA", str(stats.get("avg_reba", "N/A")) if "avg_reba" in stats else "N/A"],
                    ["Anomaly Count", str(stats.get("anomaly_count", 0))],
                ]
                
                # Add risk distribution
                risk_dist = stats.get("risk_distribution", {})
                for level, count in risk_dist.items():
                    stats_data.append([f"Risk Level: {level}", str(count)])
                
                stats_table = Table(stats_data, colWidths=[8*cm, 6*cm])
                stats_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#34495E')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('TEXTCOLOR', (0, 1), (-1, -1), colors.black),
                    ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                    ('FONTSIZE', (0, 1), (-1, -1), 10),
                    ('GRID', (0, 0), (-1, -1), 1, colors.grey),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ]))
                story.append(stats_table)
                story.append(Spacer(1, 20))
            
            # Joint angle statistics
            if stats:
                story.append(Paragraph("Joint Angle Analysis", styles['Heading2']))
                story.append(Spacer(1, 10))
                
                joint_data = [["Joint", "Min (°)", "Max (°)", "Mean (°)", "Std Dev"]]
                
                joint_keys = ["neck_flexion", "trunk_flexion", "shoulder_avg", 
                            "elbow_avg", "wrist_avg", "knee_avg"]
                
                for joint in joint_keys:
                    if joint in stats:
                        joint_stats = stats[joint]
                        joint_data.append([
                            joint.replace('_', ' ').title(),
                            str(joint_stats.get("min", 0)),
                            str(joint_stats.get("max", 0)),
                            str(joint_stats.get("mean", 0)),
                            str(joint_stats.get("stdev", 0))
                        ])
                
                joint_table = Table(joint_data, colWidths=[4*cm, 3*cm, 3*cm, 3*cm, 3*cm])
                joint_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#34495E')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 10),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.grey),
                ]))
                story.append(joint_table)
                story.append(Spacer(1, 20))
            
            # Recommendations - CORRECTED LINE 175
            story.append(Paragraph("Recommendations", styles['Heading2']))
            story.append(Spacer(1, 10))
            
            # Get average scores for recommendations
            avg_rula = float(stats.get("avg_rula", 0)) if stats and "avg_rula" in stats else 0
            avg_reba = float(stats.get("avg_reba", 0)) if stats and "avg_reba" in stats else 0
            
            recommendations = []
            if avg_rula > 5 or avg_reba > 5:
                recommendations.append("• HIGH RISK detected: Immediate ergonomic intervention required")
                recommendations.append("• Adjust workstations to maintain neutral postures")
                recommendations.append("• Increase frequency of micro-breaks")
            elif avg_rula > 3 or avg_reba > 3:
                recommendations.append("• MODERATE RISK: Further investigation recommended")
                recommendations.append("• Consider workstation modifications")
                recommendations.append("• Provide ergonomic training")
            else:
                recommendations.append("• LOW RISK: Maintain current ergonomic practices")
                recommendations.append("• Continue regular posture monitoring")
            
            recommendations.extend([
                "• Ensure proper chair and desk height adjustment",
                "• Position monitors at eye level",
                "• Take regular breaks every 30-60 minutes",
                "• Perform stretching exercises throughout the day"
            ])
            
            for rec in recommendations:
                story.append(Paragraph(rec, styles['Normal']))
                story.append(Spacer(1, 5))
            
            # Build PDF
            doc.build(story)
            logger.info(f"PDF report generated: {pdf_path}")
            return str(pdf_path)
            
        except Exception as e:
            logger.error(f"PDF generation failed: {e}")
            return None
    
    def get_pdf_path(self, session_id: str) -> str:
        """Get PDF file path for session"""
        return str(self.output_dir / f"report_{session_id}.pdf")