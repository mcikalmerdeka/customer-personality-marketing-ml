def get_cluster_interpretations():
    """Business narrative for the four K-means segments.

    Cluster IDs match the deployed model and ``data/customer_segments.csv``.
    Percentages come from the 1,861-customer modelling base after IQR filtering.
    """
    return {
        "title": "Major Findings",
        "clusters": {
            0: {
                "name": "Premium Engaged Customers",
                "percentage": "27.19%",
                "description": "The highest-value segment. These customers have the highest campaign acceptance, income, total spending, purchase frequency, and conversion rate (mean CVR around 7.3). Their web visit frequency is the lowest of the four groups, which suggests they respond to well-targeted campaigns rather than heavy browsing. They are the clearest candidate for premium offers and retention investment.",
                "recommendations": {
                    "Premium Experience Enhancement": "Develop an exclusive shopping experience for this high-value segment: priority customer service, early access to new products, and VIP events. Their high income and strong buying intent make premium treatment defensible.",
                    "Advanced Personalization": "Use their purchase history and campaign response data to anticipate needs. Proactive recommendations and tailored messaging should protect a segment that already converts well.",
                },
            },
            1: {
                "name": "High-Browse Low-Convert",
                "percentage": "27.67%",
                "description": "A large segment with the highest website visit frequency but minimal campaign engagement. Income, spending, and CVR are all low (mean CVR around 1.1). They browse often but rarely buy, so the opportunity is to remove conversion friction rather than increase reach.",
                "recommendations": {
                    "Friction Point Analysis & Resolution": "Map the user journey for these frequent browsers: landing pages, checkout steps, exit points, and abandonment reasons. Run A/B tests on the highest-drop-off steps before spending more on acquisition.",
                    "Value-Based Pricing Strategy": "Align entry-level products, instalment plans, or starter bundles with their lower income. Tiered pricing keeps the offer accessible without discounting premium segments.",
                },
            },
            2: {
                "name": "Mid-Tier Active Customers",
                "percentage": "28.26%",
                "description": "The largest segment and the most balanced. They browse frequently, accept campaigns at a moderate rate, earn middle-range incomes, and convert at a steady 2-3%. They are not yet premium customers, but their behaviour shows room to grow with the right incentives.",
                "recommendations": {
                    "Strategic Upgrade Path": "Design a visible path toward premium spending: tiered rewards, thresholds with clear benefits, and incentives for increasing purchase frequency.",
                    "Engagement Optimization": "Use their browsing and moderate campaign responsiveness to time offers better. Test messaging and channel mixes rather than increasing campaign volume.",
                },
            },
            3: {
                "name": "Low-Engagement Customers",
                "percentage": "16.87%",
                "description": "The smallest segment, with low web visits, low campaign acceptance, low spending, and low CVR (around 1.3). Income is slightly higher than the High-Browse group, so the issue looks more like disengagement than affordability. Re-engagement or a fit assessment is the priority.",
                "recommendations": {
                    "Re-engagement Campaign": "Run a focused win-back programme: short surveys to understand disengagement, targeted promotions, and a simplified path back to purchase.",
                    "Customer Journey Evaluation": "Audit where this segment drops off and whether the product mix fits them. Triggered communications at key touchpoints may be more effective than broad campaigns.",
                },
            },
        },
        "cross_cluster_initiatives": {
            "Segmented Marketing Automation": "Build automated workflows per segment so messaging and offers reflect browsing patterns, income, and historical response rates instead of one broadcast campaign.",
            "Data-Driven Personalization": "Adapt content, pricing, and promotions to segment membership and individual behaviour, with explicit goals for moving customers up the value chain.",
        },
    }
