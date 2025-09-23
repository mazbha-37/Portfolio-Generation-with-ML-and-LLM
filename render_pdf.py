from jinja2 import Template
import json
import requests
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem, Table, TableStyle, Image
from reportlab.lib.units import inch
from reportlab.lib.colors import HexColor, gray, white

def render_pdf(portfolio_json_path, theme='minimal'):
    """Render portfolio to PDF with beautiful design using ReportLab."""
    with open(portfolio_json_path, 'r') as f:
        portfolio = json.load(f)

    # Create PDF document
    pdf_filename = f"portfolio_{theme}.pdf"
    doc = SimpleDocTemplate(
        pdf_filename,
        pagesize=letter,
        rightMargin=72,
        leftMargin=72,
        topMargin=72,
        bottomMargin=18
    )
    styles = getSampleStyleSheet()

    # Color scheme based on theme
    primary_color = '#2563eb' if theme == 'modern' else '#1f2937'
    accent_color = '#3b82f6' if theme == 'modern' else '#6b7280'
    bg_color = '#f8fafc' if theme == 'modern' else white

    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Title'],
        fontSize=28,
        spaceAfter=20,
        textColor=primary_color,
        alignment=1,  # Center alignment
        fontName='Helvetica-Bold'
    )

    section_heading_style = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading1'],
        fontSize=18,
        spaceAfter=15,
        textColor=primary_color,
        borderColor=accent_color,
        borderWidth=0,
        borderPadding=5,
        backgroundColor=bg_color if theme == 'modern' else white,
        borderRadius=3,
        fontName='Helvetica-Bold'
    )

    subsection_heading_style = ParagraphStyle(
        'SubsectionHeading',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=10,
        textColor=accent_color,
        fontName='Helvetica-Bold'
    )

    normal_style = ParagraphStyle(
        'NormalText',
        parent=styles['Normal'],
        fontSize=11,
        spaceAfter=8,
        leading=14
    )

    label_style = ParagraphStyle(
        'Label',
        parent=normal_style,
        fontName='Helvetica-Bold',
        textColor=primary_color
    )

    # Build content
    content = []

    # Header section with background
    if theme == 'modern':
        content.append(Spacer(1, 0.3*inch))

    # Profile Picture and Basic Info
    if 'avatarUrl' in portfolio and portfolio['avatarUrl']:
        try:
            # Download and add avatar image
            response = requests.get(portfolio['avatarUrl'])
            if response.status_code == 200:
                avatar_data = BytesIO(response.content)
                # Create image element (1 inch square)
                avatar = Image(avatar_data, width=1*inch, height=1*inch)
                content.append(avatar)
                content.append(Spacer(1, 0.1*inch))
        except Exception as e:
            # Fallback to text if image fails to load
            content.append(Paragraph('<b>Profile Picture:</b>', label_style))
            content.append(Paragraph(f"Avatar: {portfolio['avatarUrl']}", normal_style))
            content.append(Spacer(1, 0.1*inch))

    # Location and Website
    contact_info = []
    if 'location' in portfolio and portfolio['location']:
        contact_info.append(f"📍 {portfolio['location']}")
    if 'websiteUrl' in portfolio and portfolio['websiteUrl']:
        contact_info.append(f"🌐 {portfolio['websiteUrl']}")

    if contact_info:
        content.append(Paragraph('<b>Contact Information</b>', label_style))
        content.append(Paragraph(' | '.join(contact_info), normal_style))
        content.append(Spacer(1, 0.15*inch))

    # Title
    content.append(Paragraph(portfolio['name'], title_style))
    content.append(Spacer(1, 0.1*inch))

    # Headline with elegant styling
    content.append(Paragraph(f"<i>{portfolio['headline']}</i>", normal_style))
    content.append(Spacer(1, 0.15*inch))

    # Summary section - single line
    summary_style = ParagraphStyle(
        'Summary',
        parent=normal_style,
        fontSize=11,
        textColor=primary_color,
        fontName='Helvetica-Oblique'
    )

    content.append(Paragraph('<b>Summary</b>', label_style))
    content.append(Paragraph(portfolio['summary'], summary_style))
    content.append(Spacer(1, 0.3*inch))

    # Skills section
    content.append(Paragraph('Skills & Expertise', section_heading_style))

    # Create skill tags with better styling
    skill_data = []
    for i, skill in enumerate(portfolio['skills']):
        skill_data.append([
            Paragraph(f'<b>•</b>', normal_style),
            Paragraph(skill, normal_style)
        ])

    if skill_data:
        skill_table = Table(skill_data, colWidths=[0.3*inch, 4*inch])
        skill_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('FONTSIZE', (1, 0), (1, -1), 10),
        ]))
        content.append(skill_table)

    content.append(Spacer(1, 0.3*inch))

    # Behavior Profile section - formatted as separate lines
    content.append(Paragraph('Developer Behavior Profile', section_heading_style))

    # Create behavior profile as separate lines in a nice table format
    behavior_items = portfolio['behavior_profile'].items()
    behavior_data = [[Paragraph('<b>Profile Analysis</b>', label_style), '']]

    for key, value in behavior_items:
        # Format key names nicely
        formatted_key = key.replace('_', ' ').title()
        behavior_data.append([
            Paragraph(f'<b>{formatted_key}:</b>', label_style),
            Paragraph(str(value), normal_style)
        ])

    behavior_table = Table(behavior_data, colWidths=[1.5*inch, 3.5*inch])
    behavior_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), bg_color if theme == 'modern' else gray),
        ('TEXTCOLOR', (0, 0), (-1, 0), primary_color),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 3),
        ('GRID', (0, 1), (-1, -1), 0.5, gray),
    ]))
    content.append(behavior_table)
    content.append(Spacer(1, 0.3*inch))

    # Top Projects section
    content.append(Paragraph('Featured Projects', section_heading_style))

    for i, proj in enumerate(portfolio['top_projects']):
        # Project header with number
        project_title = f"Project {i+1}: {proj['name']}"
        content.append(Paragraph(project_title, subsection_heading_style))

        # Project details in a structured format
        project_data = [
            [Paragraph('<b>Repository URL:</b>', label_style), Paragraph(proj['url'], normal_style)],
            [Paragraph('<b>Highlights:</b>', label_style), Paragraph(proj['highlights'][0], normal_style)],
        ]

        # Add commits if available
        if 'commits' in proj and proj['commits'] > 0:
            project_data.append([
                Paragraph('<b>Commits:</b>', label_style),
                Paragraph(f"{proj['commits']:,} commits", normal_style)
            ])

        # Add forks if available
        if 'forks' in proj and proj['forks'] > 0:
            project_data.append([
                Paragraph('<b>Forks:</b>', label_style),
                Paragraph(f"{proj['forks']:,} forks", normal_style)
            ])

        if proj['tech']:
            project_data.append([
                Paragraph('<b>Technologies:</b>', label_style),
                Paragraph(', '.join(proj['tech']), normal_style)
            ])

        # Add primary language if available
        if 'primaryLanguage' in proj and proj['primaryLanguage']:
            project_data.append([
                Paragraph('<b>Primary Language:</b>', label_style),
                Paragraph(proj['primaryLanguage'], normal_style)
            ])

        # Add description if available and not empty
        if 'description' in proj and proj['description'] and len(proj['description']) > 10:
            project_data.append([
                Paragraph('<b>Description:</b>', label_style),
                Paragraph(proj['description'][:200] + '...' if len(proj['description']) > 200 else proj['description'], normal_style)
            ])

        project_data.extend([
            [Paragraph('<b>Impact:</b>', label_style), Paragraph(proj['impact'], normal_style)],
            [Paragraph('<b>Timeline:</b>', label_style), Paragraph(proj['timeline'], normal_style)],
        ])

        project_table = Table(project_data, colWidths=[1.2*inch, 3.8*inch])
        project_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('FONTSIZE', (1, 0), (1, -1), 10),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('GRID', (0, 0), (0, -1), 0.5, gray),  # Vertical line for labels
        ]))
        content.append(project_table)
        content.append(Spacer(1, 0.2*inch))

    # Total Statistics section - comprehensive stats (moved after projects)
    if 'total_stats' in portfolio:
        content.append(Paragraph('GitHub Statistics', section_heading_style))

        stats_data = [[Paragraph('<b>GitHub Metrics</b>', label_style), '']]
        stats = portfolio['total_stats']

        stats_data.extend([
            [Paragraph('<b>Followers:</b>', label_style), Paragraph(f"{stats['followers']:,}", normal_style)],
            [Paragraph('<b>Total Stars:</b>', label_style), Paragraph(f"{stats['total_stars']:,}", normal_style)],
            [Paragraph('<b>Total Forks:</b>', label_style), Paragraph(f"{stats['total_forks']:,}", normal_style)],
            [Paragraph('<b>Total Commits:</b>', label_style), Paragraph(f"{stats['total_commits']:,}", normal_style)],
            [Paragraph('<b>PR Reviews:</b>', label_style), Paragraph(f"{stats['total_pr_reviews']:,}", normal_style)],
            [Paragraph('<b>Issues Solved:</b>', label_style), Paragraph(f"{stats['total_issues_solved']:,}", normal_style)],
        ])

        stats_table = Table(stats_data, colWidths=[1.5*inch, 3.5*inch])
        stats_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), bg_color if theme == 'modern' else gray),
            ('TEXTCOLOR', (0, 0), (-1, 0), primary_color),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 1), (-1, -1), 3),
            ('GRID', (0, 1), (-1, -1), 0.5, gray),
        ]))
        content.append(stats_table)
        content.append(Spacer(1, 0.3*inch))

    # Footer with metadata
    if theme == 'modern':
        content.append(Spacer(1, 0.5*inch))
        footer_style = ParagraphStyle(
            'Footer',
            parent=normal_style,
            fontSize=9,
            textColor='#9ca3af',
            alignment=1
        )
        meta_info = f"Generated from GitHub profile: {portfolio['meta']['github_username']} | {portfolio['meta']['generated_at'][:19]}"
        content.append(Paragraph(meta_info, footer_style))

    # Build PDF
    doc.build(content)
    print(f"Rendered beautiful PDF: {pdf_filename}")

# Example usage
# render_pdf('portfolio.json', 'minimal')
# render_pdf('portfolio.json', 'modern')
