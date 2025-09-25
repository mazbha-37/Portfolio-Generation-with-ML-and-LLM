from jinja2 import Template
import json
import os
import requests
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem, Table, TableStyle, Image
from reportlab.lib.units import inch
from reportlab.lib.colors import HexColor, gray, white

def render_html_portfolio(portfolio_json_path, theme='professional'):
    """Render portfolio to professional HTML with clean, corporate design."""
    with open(portfolio_json_path, 'r') as f:
        portfolio = json.load(f)

    # Create folders if they don't exist
    html_dir = 'generated_htmls'
    os.makedirs(html_dir, exist_ok=True)

    html_template = Template("""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{ portfolio.name }} - Portfolio</title>
    <style type="text/css">
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        :root {
            --primary-color: {% if theme == 'professional' %}#1a365d{% else %}#2d3748{% endif %};
            --secondary-color: {% if theme == 'professional' %}#2b6cb0{% else %}#4a5568{% endif %};
            --accent-color: {% if theme == 'professional' %}#3182ce{% else %}#718096{% endif %};
            --text-primary: #2d3748;
            --text-secondary: #4a5568;
            --text-light: #718096;
            --background-primary: #ffffff;
            --background-secondary: #f7fafc;
            --border-color: #e2e8f0;
            --border-light: #edf2f7;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            line-height: 1.6;
            color: var(--text-primary);
            background-color: var(--background-secondary);
        }

        .container {
            max-width: 1000px;
            margin: 0 auto;
            background-color: var(--background-primary);
            min-height: 100vh;
        }

        .header {
            background-color: var(--primary-color);
            color: white;
            padding: 2rem;
            border-bottom: 3px solid var(--accent-color);
        }

        .header-content {
            display: grid;
            grid-template-columns: auto 1fr;
            gap: 2rem;
            align-items: center;
            max-width: 100%;
        }

        .profile-avatar {
            width: 100px;
            height: 100px;
            border-radius: 50%;
            border: 3px solid white;
            object-fit: cover;
        }

        .profile-avatar-placeholder {
            width: 100px;
            height: 100px;
            border-radius: 50%;
            border: 3px solid white;
            background-color: var(--secondary-color);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 2rem;
            font-weight: bold;
            color: white;
        }

        .profile-info h1 {
            font-size: 2.2rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }

        .profile-info .headline {
            font-size: 1.1rem;
            opacity: 0.9;
            margin-bottom: 1rem;
            font-weight: 300;
        }

        .contact-info {
            display: flex;
            gap: 2rem;
            flex-wrap: wrap;
        }

        .contact-item {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.9rem;
        }

        .contact-item a {
            color: white;
            text-decoration: none;
        }

        .contact-item a:hover {
            text-decoration: underline;
        }

        .main-content {
            padding: 2rem;
        }

        .section {
            margin-bottom: 2.5rem;
        }

        .section-title {
            font-size: 1.5rem;
            font-weight: 600;
            color: var(--primary-color);
            margin-bottom: 1rem;
            padding-bottom: 0.5rem;
            border-bottom: 2px solid var(--border-color);
        }

        .summary {
            font-size: 1rem;
            line-height: 1.7;
            color: var(--text-secondary);
            padding: 1.5rem;
            background-color: var(--background-secondary);
            border-left: 4px solid var(--accent-color);
            border-radius: 0 4px 4px 0;
        }

        .skills-container {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 0.75rem;
        }

        .skill-item {
            background-color: var(--background-secondary);
            border: 1px solid var(--border-color);
            padding: 0.75rem 1rem;
            text-align: center;
            font-weight: 500;
            color: var(--text-primary);
            border-radius: 4px;
        }

        .behavior-profile {
            background-color: var(--background-secondary);
            border: 1px solid var(--border-color);
            border-radius: 4px;
        }

        .behavior-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 0;
        }

        .behavior-item {
            padding: 1rem;
            border-right: 1px solid var(--border-light);
            border-bottom: 1px solid var(--border-light);
        }

        .behavior-item:last-child,
        .behavior-item:nth-child(even) {
            border-right: none;
        }

        .behavior-label {
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--text-light);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.25rem;
        }

        .behavior-value {
            font-size: 1rem;
            font-weight: 500;
            color: var(--text-primary);
        }

        .projects-container {
            display: grid;
            gap: 1.5rem;
        }

        .project-card {
            border: 1px solid var(--border-color);
            border-radius: 4px;
            overflow: hidden;
            background-color: var(--background-primary);
        }

        .project-header {
            background-color: var(--primary-color);
            color: white;
            padding: 1rem 1.5rem;
            border-bottom: 1px solid var(--border-color);
        }

        .project-title {
            font-size: 1.25rem;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }

        .project-subtitle {
            font-size: 0.85rem;
            opacity: 0.8;
        }

        .project-highlight {
            font-size: 0.9rem;
            opacity: 0.9;
            margin-top: 0.5rem;
        }

        .project-content {
            padding: 1.5rem;
        }

        .project-meta {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 1rem;
        }

        .meta-item {
            display: flex;
            flex-direction: column;
        }

        .meta-label {
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--text-light);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.25rem;
        }

        .meta-value {
            font-size: 0.9rem;
            color: var(--text-primary);
        }

        .meta-value a {
            color: var(--accent-color);
            text-decoration: none;
        }

        .meta-value a:hover {
            text-decoration: underline;
        }

        .tech-list {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }

        .tech-item {
            background-color: var(--background-secondary);
            border: 1px solid var(--border-color);
            padding: 0.25rem 0.75rem;
            border-radius: 3px;
            font-size: 0.8rem;
            color: var(--text-secondary);
        }

        .project-details {
            border-top: 1px solid var(--border-light);
            padding-top: 1rem;
            margin-top: 1rem;
        }

        .detail-row {
            display: grid;
            grid-template-columns: 100px 1fr;
            gap: 1rem;
            margin-bottom: 0.75rem;
            align-items: start;
        }

        .detail-label {
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--text-light);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .detail-value {
            font-size: 0.9rem;
            color: var(--text-primary);
            line-height: 1.5;
        }

        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 1rem;
            background-color: var(--background-secondary);
            padding: 1.5rem;
            border: 1px solid var(--border-color);
            border-radius: 4px;
        }

        .stat-item {
            text-align: center;
            padding: 1rem;
            background-color: var(--background-primary);
            border: 1px solid var(--border-light);
            border-radius: 4px;
        }

        .stat-number {
            font-size: 1.75rem;
            font-weight: 600;
            color: var(--primary-color);
            margin-bottom: 0.25rem;
            display: block;
        }

        .stat-label {
            font-size: 0.8rem;
            font-weight: 500;
            color: var(--text-light);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .footer {
            background-color: var(--primary-color);
            color: white;
            text-align: center;
            padding: 1.5rem;
            font-size: 0.85rem;
            opacity: 0.8;
        }

        @media (max-width: 768px) {
            .header-content {
                grid-template-columns: 1fr;
                text-align: center;
                gap: 1rem;
            }

            .contact-info {
                justify-content: center;
                gap: 1rem;
            }

            .main-content {
                padding: 1.5rem;
            }

            .project-meta {
                grid-template-columns: 1fr;
            }

            .detail-row {
                grid-template-columns: 1fr;
                gap: 0.25rem;
            }

            .stats-grid {
                grid-template-columns: repeat(2, 1fr);
            }
        }

        @media print {
            body {
                background-color: white !important;
                -webkit-print-color-adjust: exact;
                color-adjust: exact;
            }

            .container {
                box-shadow: none !important;
                background-color: white !important;
            }

            .header {
                background-color: var(--primary-color) !important;
                -webkit-print-color-adjust: exact;
                color-adjust: exact;
            }

            /* Ensure all elements are visible in print */
            * {
                visibility: visible !important;
                display: block !important;
                position: static !important;
            }

            /* Hide any stray CSS content that might appear */
            style {
                display: none !important;
            }

            /* Prevent CSS from being rendered as text */
            head, title, meta, link, script {
                display: none !important;
            }

            /* Better page breaks for PDF */
            .section {
                page-break-inside: avoid;
            }

            .project-card {
                page-break-inside: avoid;
                margin-bottom: 1rem;
            }

            .skills-container {
                display: flex !important;
                flex-wrap: wrap !important;
                justify-content: space-between !important;
            }

            .skill-item {
                flex: 0 0 30% !important;
                margin: 0.25rem !important;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- Header Section -->
        <header class="header">
            <div class="header-content">
                <div class="profile-image">
                    {% if portfolio.avatarUrl %}
                    <img src="{{ portfolio.avatarUrl }}" alt="{{ portfolio.name }}" class="profile-avatar">
                    {% else %}
                    <div class="profile-avatar-placeholder">
                        {{ portfolio.name[0] if portfolio.name else 'N/A' }}
                    </div>
                    {% endif %}
                </div>

                <div class="profile-info">
                    <h1>{{ portfolio.name if portfolio.name else 'Portfolio' }}</h1>
                    <div class="headline">{{ portfolio.headline if portfolio.headline else '' }}</div>

                    <div class="contact-info">
                        {% if portfolio.location %}
                        <div class="contact-item">
                            <span>📍</span>
                            <span>{{ portfolio.location }}</span>
                        </div>
                        {% endif %}

                        {% if portfolio.websiteUrl %}
                        <div class="contact-item">
                            <span>🌐</span>
                            <a href="{{ portfolio.websiteUrl }}" target="_blank">{{ portfolio.websiteUrl.replace('https://', '').replace('http://', '') }}</a>
                        </div>
                        {% endif %}

                        {% if portfolio.meta and portfolio.meta.github_username %}
                        <div class="contact-item">
                            <span>⚡</span>
                            <a href="https://github.com/{{ portfolio.meta.github_username }}" target="_blank">github.com/{{ portfolio.meta.github_username }}</a>
                        </div>
                        {% endif %}
                    </div>
                </div>
            </div>
        </header>

        <main class="main-content">
            <!-- Summary Section -->
            {% if portfolio.summary %}
            <section class="section">
                <h2 class="section-title">Professional Summary</h2>
                <div class="summary">{{ portfolio.summary }}</div>
            </section>
            {% endif %}

            <!-- Skills Section -->
            {% if portfolio.skills and portfolio.skills|length > 0 %}
            <section class="section">
                <h2 class="section-title">Technical Skills</h2>
                <div class="skills-container">
                    {% for skill in portfolio.skills %}
                    <div class="skill-item">{{ skill }}</div>
                    {% endfor %}
                </div>
            </section>
            {% endif %}

            <!-- Behavior Profile Section -->
            {% if portfolio.behavior_profile and portfolio.behavior_profile|length > 0 %}
            <section class="section">
                <h2 class="section-title">Professional Profile</h2>
                <div class="behavior-profile">
                    <div class="behavior-grid">
                        {% for key, value in portfolio.behavior_profile.items() %}
                        <div class="behavior-item">
                            <div class="behavior-label">{{ key.replace('_', ' ').title() }}</div>
                            <div class="behavior-value">{{ value }}</div>
                        </div>
                        {% endfor %}
                    </div>
                </div>
            </section>
            {% endif %}

            <!-- Projects Section -->
            {% if portfolio.top_projects and portfolio.top_projects|length > 0 %}
            <section class="section">
                <h2 class="section-title">Key Projects</h2>
                <div class="projects-container">
                    {% for project in portfolio.top_projects %}
                    <article class="project-card">
                        <div class="project-header">
                            <div class="project-subtitle">Project {{ loop.index }}</div>
                            <div class="project-title">{{ project.name if project.name else 'Untitled Project' }}</div>
                            {% if project.highlights and project.highlights|length > 0 %}
                            <div class="project-highlight">{{ project.highlights[0] }}</div>
                            {% endif %}
                        </div>

                        <div class="project-content">
                            <div class="project-meta">
                                {% if project.url %}
                                <div class="meta-item">
                                    <div class="meta-label">Repository</div>
                                    <div class="meta-value">
                                        <a href="{{ project.url }}" target="_blank">{{ project.url.split('/')[-1] if '/' in project.url else project.url }}</a>
                                    </div>
                                </div>
                                {% endif %}

                                {% if project.primaryLanguage %}
                                <div class="meta-item">
                                    <div class="meta-label">Primary Language</div>
                                    <div class="meta-value">{{ project.primaryLanguage }}</div>
                                </div>
                                {% endif %}

                                {% if project.commits and project.commits > 0 %}
                                <div class="meta-item">
                                    <div class="meta-label">Commits</div>
                                    <div class="meta-value">{{ "{:,}".format(project.commits) }}</div>
                                </div>
                                {% endif %}

                                {% if project.forks and project.forks > 0 %}
                                <div class="meta-item">
                                    <div class="meta-label">Forks</div>
                                    <div class="meta-value">{{ "{:,}".format(project.forks) }}</div>
                                </div>
                                {% endif %}
                            </div>

                            {% if project.tech and project.tech|length > 0 %}
                            <div class="meta-item">
                                <div class="meta-label">Technologies</div>
                                <div class="tech-list">
                                    {% for tech in project.tech %}
                                    <span class="tech-item">{{ tech }}</span>
                                    {% endfor %}
                                </div>
                            </div>
                            {% endif %}

                            <div class="project-details">
                                {% if project.description and project.description|length > 10 %}
                                <div class="detail-row">
                                    <div class="detail-label">Description</div>
                                    <div class="detail-value">{{ project.description }}</div>
                                </div>
                                {% endif %}

                                {% if project.impact %}
                                <div class="detail-row">
                                    <div class="detail-label">Impact</div>
                                    <div class="detail-value">{{ project.impact }}</div>
                                </div>
                                {% endif %}

                                {% if project.timeline %}
                                <div class="detail-row">
                                    <div class="detail-label">Timeline</div>
                                    <div class="detail-value">{{ project.timeline }}</div>
                                </div>
                                {% endif %}
                            </div>
                        </div>
                    </article>
                    {% endfor %}
                </div>
            </section>
            {% endif %}

            <!-- Statistics Section -->
            {% if portfolio.total_stats %}
            <section class="section">
                <h2 class="section-title">GitHub Metrics</h2>
                <div class="stats-grid">
                    {% if portfolio.total_stats.followers is defined %}
                    <div class="stat-item">
                        <span class="stat-number">{{ "{:,}".format(portfolio.total_stats.followers) }}</span>
                        <div class="stat-label">Followers</div>
                    </div>
                    {% endif %}

                    {% if portfolio.total_stats.total_stars is defined %}
                    <div class="stat-item">
                        <span class="stat-number">{{ "{:,}".format(portfolio.total_stats.total_stars) }}</span>
                        <div class="stat-label">Total Stars</div>
                    </div>
                    {% endif %}

                    {% if portfolio.total_stats.total_commits is defined %}
                    <div class="stat-item">
                        <span class="stat-number">{{ "{:,}".format(portfolio.total_stats.total_commits) }}</span>
                        <div class="stat-label">Total Commits</div>
                    </div>
                    {% endif %}

                    {% if portfolio.total_stats.total_pr_reviews is defined %}
                    <div class="stat-item">
                        <span class="stat-number">{{ "{:,}".format(portfolio.total_stats.total_pr_reviews) }}</span>
                        <div class="stat-label">PR Reviews</div>
                    </div>
                    {% endif %}

                    {% if portfolio.total_stats.total_issues_solved is defined %}
                    <div class="stat-item">
                        <span class="stat-number">{{ "{:,}".format(portfolio.total_stats.total_issues_solved) }}</span>
                        <div class="stat-label">Issues Solved</div>
                    </div>
                    {% endif %}

                    {% if portfolio.total_stats.total_forks is defined %}
                    <div class="stat-item">
                        <span class="stat-number">{{ "{:,}".format(portfolio.total_stats.total_forks) }}</span>
                        <div class="stat-label">Total Forks</div>
                    </div>
                    {% endif %}
                </div>
            </section>
            {% endif %}
        </main>

        <footer class="footer">
            {% if portfolio.meta and portfolio.meta.github_username and portfolio.meta.generated_at %}
            Generated from GitHub profile: {{ portfolio.meta.github_username }} | {{ portfolio.meta.generated_at[:19].replace('T', ' ') }}
            {% endif %}
        </footer>
    </div>
</body>
</html>
    """)

    # Render the template with portfolio data
    html_content = html_template.render(portfolio=portfolio, theme=theme)

    # Save HTML file to generated_htmls/
    base_name = os.path.splitext(os.path.basename(portfolio_json_path))[0]
    html_filename = os.path.join(html_dir, f"portfolio_{theme}_{base_name}.html")
    with open(html_filename, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"✅ Generated professional HTML portfolio: {html_filename}")
    return html_filename

def render_pdf_portfolio(portfolio_json_path, theme='minimal'):
    """Render portfolio to PDF with beautiful design using ReportLab."""
    with open(portfolio_json_path, 'r') as f:
        portfolio = json.load(f)

    # Create folders if they don't exist
    pdf_dir = 'generated_pdfs'
    os.makedirs(pdf_dir, exist_ok=True)

    # Create PDF document
    base_name = os.path.splitext(os.path.basename(portfolio_json_path))[0]
    pdf_filename = os.path.join(pdf_dir, f"portfolio_{theme}_{base_name}.pdf")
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
    print(f"✅ Rendered beautiful PDF: {pdf_filename}")
    return pdf_filename

def create_portfolio_suite(portfolio_json_path):
    """Create professional portfolio in multiple themes with both HTML and PDF."""

    print("🚀 Creating Professional Portfolio Suite...")

    # Generate professional theme versions
    professional_html = render_html_portfolio(portfolio_json_path, 'professional')
    professional_pdf = render_pdf_portfolio(portfolio_json_path, 'minimal')  # Use minimal for PDF as it's cleaner

    # Generate minimal theme versions
    minimal_html = render_html_portfolio(portfolio_json_path, 'minimal')
    minimal_pdf = render_pdf_portfolio(portfolio_json_path, 'modern')  # Use modern for PDF as it's more styled

    print(f"""
📁 Professional Portfolio Suite Generated Successfully!

   💼 Professional Theme HTML: {professional_html} (in generated_htmls/)
   💼 Professional Theme PDF: {professional_pdf} (in generated_pdfs/)
   📋 Minimal Theme HTML: {minimal_html} (in generated_htmls/)
   📋 Minimal Theme PDF: {minimal_pdf} (in generated_pdfs/)

   📄 You now have both beautiful HTML versions for web viewing and clean PDF versions for sharing!
    """)

    return [professional_html, professional_pdf, minimal_html, minimal_pdf]

# Integration with existing workflow
if __name__ == "__main__":
    # Example usage - replace with your actual portfolio.json path
    portfolio_json_file = "portfolio.json"

    if os.path.exists(portfolio_json_file):
        # Generate professional PDF portfolio
        create_portfolio_suite(portfolio_json_file)
    else:
        print("❌ Portfolio JSON file not found. Please ensure your JSON file exists.")
        print("💡 This script requires your existing portfolio.json file to work.")
        print("🔧 Run your existing portfolio generation script first to create the JSON data.")