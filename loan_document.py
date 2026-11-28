"""
Hardcoded 3-page Banking -> Loan policy document for the RAG chatbot.

Each page is stored with its page number, section title, and structured text
so the FAISS index and UI can cite exact pages and let users verify grounding.
"""

DOCUMENT_TITLE = "Apex National Bank — Retail & MSME Loan Policy Guide (2026 Edition)"
DOCUMENT_ID = "ANB-LOAN-POL-2026-v3.2"

LOAN_DOCUMENT_PAGES = [
    {
        "page": 1,
        "title": "Page 1: Loan Products, Eligibility Criteria & Borrowing Limits",
        "content": """APEX NATIONAL BANK — RETAIL & MSME LOAN POLICY GUIDE (2026 EDITION)
Document ID: ANB-LOAN-POL-2026-v3.2 | Effective Date: January 1, 2026
PAGE 1 OF 3 — LOAN PRODUCTS, ELIGIBILITY CRITERIA & BORROWING LIMITS

1.1 Overview of Loan Offerings
Apex National Bank provides four standardized lending products to resident individuals, salaried professionals, self-employed professionals, and registered Micro, Small, and Medium Enterprises (MSMEs). All loan applications undergo automated credit bureau screening, income verification, and collateral assessment (where applicable).

1.2 Home Horizon Mortgage Loan (Secured)
- Purpose: Purchase of ready-to-move residential property, home construction, or balance transfer of an existing mortgage.
- Loan Amount: Minimum USD 50,000; Maximum USD 2,500,000.
- Tenure: 5 years to 30 years.
- Loan-to-Value (LTV) Cap: Up to 80% of appraised property value for loans up to USD 750,000; up to 75% for loans above USD 750,000.
- Applicant Eligibility: Minimum age 21 years at application; maximum age 70 years at loan maturity. Minimum credit score of 700. Maximum total Debt-to-Income (DTI) ratio of 43%, including the proposed mortgage EMI.
- Co-Applicants: Up to two earning co-applicants (spouse, parents, or adult children) may be included to enhance borrowing capacity.

1.3 Auto Drive Vehicle Loan (Secured)
- Purpose: Financing of new passenger cars, electric vehicles (EVs), plug-in hybrids, and certified pre-owned vehicles under 5 years old.
- Loan Amount: Minimum USD 5,000; Maximum USD 120,000.
- Tenure: 12 months to 84 months (maximum 60 months for pre-owned vehicles).
- Financing Cap: Up to 90% of on-road price for new EVs and hybrids; up to 85% for new internal combustion vehicles; up to 70% of valuation for pre-owned vehicles.
- Applicant Eligibility: Minimum credit score of 660; minimum gross annual income of USD 28,000; minimum 1 year of continuous employment or business history.

1.4 FlexiCare Personal Loan (Unsecured)
- Purpose: Debt consolidation, medical expenses, weddings, home renovation, or emergency liquidity. Prohibited uses include speculative trading, cryptocurrency purchases, and gambling.
- Loan Amount: Minimum USD 2,000; Maximum USD 50,000.
- Tenure: 12 months to 60 months.
- Applicant Eligibility: Minimum credit score of 680; minimum gross annual income of USD 36,000; maximum DTI ratio of 40%. Salaried applicants must have at least 12 months of total work experience and 6 months with their current employer. Self-employed applicants must demonstrate 24 months of continuous business operation with tax returns.

1.5 MSME Growth Working Capital & Term Loan
- Purpose: Inventory expansion, equipment purchase, receivables financing, and commercial expansion for businesses with annual turnover between USD 100,000 and USD 10,000,000.
- Loan Amount: Minimum USD 15,000; Maximum USD 500,000.
- Tenure: 12 months to 60 months.
- Financial Covenants: Minimum 3 years of audited financial statements, positive operating cash flow for the last 2 consecutive fiscal years, and a minimum Debt Service Coverage Ratio (DSCR) of 1.25x.
- Collateral Requirement: Loans up to USD 75,000 are eligible for collateral-free coverage under the Small Business Credit Guarantee Scheme (SBCGS). Loans above USD 75,000 require tangible collateral covering at least 110% of the sanctioned facility.""",
    },
    {
        "page": 2,
        "title": "Page 2: Interest Rates, Fees, Valuation & Prepayment Rules",
        "content": """PAGE 2 OF 3 — INTEREST RATES, FEES, VALUATION & PREPAYMENT RULES

2.1 Apex Benchmark Lending Rate (ABLR)
Floating-rate loans are indexed to the Apex Benchmark Lending Rate (ABLR), which stands at 6.25% per annum as of Q1 2026. ABLR is reviewed quarterly on January 1, April 1, July 1, and October 1, and rate resets take effect from the next billing cycle.

2.2 Interest Rate Schedule by Product
- Home Horizon Mortgage Loan:
  * Floating Rate: ABLR + 0.65% to ABLR + 1.40% (currently 6.90% to 7.65% p.a.), based on credit score and LTV tier.
  * Hybrid Fixed-to-Floating Option: Locked at 7.45% p.a. for the first 36 months, converting automatically to ABLR + 1.00% from month 37 onward.
- Auto Drive Vehicle Loan:
  * Fixed Rate: 7.20% to 9.50% p.a. depending on credit tier and vehicle age.
  * Green EV Rebate: A 0.50% p.a. interest rate discount applies to battery electric vehicles (BEVs).
- FlexiCare Personal Loan:
  * Tier A (Credit Score 750+): 10.50% p.a. fixed.
  * Tier B (Credit Score 710–749): 12.90% p.a. fixed.
  * Tier C (Credit Score 680–709): 16.75% p.a. fixed.
- MSME Growth Loan:
  * Floating Rate: ABLR + 2.25% to ABLR + 4.00% (currently 8.50% to 10.25% p.a.).

2.3 Origination, Processing & Appraisal Fees
- Home Horizon Mortgage Loan: Origination fee of 0.50% of the sanctioned loan amount, capped at USD 3,500, plus a non-refundable third-party legal and technical property appraisal fee of USD 450.
- Auto Drive Vehicle Loan: Flat processing fee of USD 175 per application.
- FlexiCare Personal Loan: Processing fee of 1.50% of the disbursed amount, deducted upfront from proceeds. This fee is 100% waived for Apex Premier Payroll checking account holders.
- MSME Growth Loan: Processing fee of 1.00% of the sanctioned limit, plus an annual credit review fee of USD 250 for facilities above USD 150,000.

2.4 Prepayment, Part-Payment & Foreclosure Rules
- Floating-Rate Home Horizon Mortgage: ZERO prepayment or foreclosure penalty at any time for individual borrowers paying from personal funds.
- Hybrid Fixed-Rate Home Mortgage (during first 36 months): Borrowers may prepay up to 20% of the opening annual principal balance each calendar year penalty-free. Prepayments exceeding 20% or full foreclosure during the fixed period incur a 2.00% charge on the excess prepaid principal.
- Auto Drive Vehicle Loan: Foreclosure is permitted after 6 EMIs; a 2.50% foreclosure charge applies on outstanding principal if closed between months 7 and 24, dropping to 1.00% from month 25 onward.
- FlexiCare Personal Loan: Subject to a 6-month lock-in period (no foreclosure allowed in the first 6 EMIs). After 6 EMIs, a 3.00% foreclosure fee applies on remaining principal, reduced to 1.50% during the final 12 months of the tenure.
- MSME Growth Loan: 2.00% prepayment fee if refinanced by another lender; 0% fee if prepaid from internal business cash flows with 30 days' prior written notice.""",
    },
    {
        "page": 3,
        "title": "Page 3: Repayment, Delinquency, Restructuring & Grievance Redressal",
        "content": """PAGE 3 OF 3 — REPAYMENT, DELINQUENCY, RESTRUCTURING & GRIEVANCE REDRESSAL

3.1 Repayment Schedule & Autopay Discount
- Borrowers may select an Equated Monthly Installment (EMI) due date of either the 5th or the 15th of each calendar month.
- All loans require an active ACH/NACH autopay mandate prior to disbursement.
- Autopay Loyalty Rebate: Borrowers maintaining an active Apex National Bank checking account for autopay receive a 0.25% p.a. interest rate reduction on Auto Drive and FlexiCare Personal Loans (not applicable to Mortgage or MSME loans).

3.2 Grace Period, Late Payment Penalties & NSF Charges
- Grace Period: A 5-calendar-day grace period applies after the scheduled EMI due date before late penalties trigger.
- Late Payment Fee: After the 5-day grace period, overdue installments attract penal interest of 2.00% per month (pro-rated daily on the overdue amount) or a flat USD 35 fee, whichever is higher.
- Returned Payment (NSF) Fee: USD 25 per failed or dishonored autopay/check attempt.

3.3 Delinquency Stages & Non-Performing Asset (NPA) Classification
- 1–30 Days Past Due (SMA-0): Automated SMS, email, and mobile app reminders; no credit bureau default reporting yet.
- 31–60 Days Past Due (SMA-1): Formal written demand notice issued, phone outreach by collections team, and account delinquency reported to national credit bureaus once past 30 days.
- 61–90 Days Past Due (SMA-2): Pre-default final notice and mandatory eligibility review for hardship restructuring.
- Over 90 Days Past Due (NPA): Account is classified as a Non-Performing Asset (NPA). For secured loans (Home Mortgage and Auto Drive), Apex issues a 60-day statutory cure notice prior to initiating collateral repossession or foreclosure proceedings.

3.4 Hardship Moratorium & Loan Restructuring
- Eligibility: Borrowers experiencing documented involuntary job loss, hospitalization/medical emergency, or federally declared natural disaster may apply for hardship relief, provided the loan account was less than 30 days past due prior to the hardship event.
- Relief Options: A one-time EMI moratorium (payment holiday) of up to 3 months, or a tenure extension of up to 24 months to lower monthly EMIs. During a moratorium, regular contractual interest continues to accrue and is added to remaining installments, while penal fees are waived.

3.5 Cooling-Off Period & Grievance Redressal
- Cooling-Off Window: Borrowers have a 3-business-day look-free cooling-off window from the date of loan disbursement to cancel the loan by returning 100% of the disbursed principal. No foreclosure penalty is charged; only simple daily interest for the days the funds were held is payable, and processing fees are refunded on Home and Auto loans.
- Escalation Matrix:
  * Level 1: Branch Loan Officer or Loan Servicing Desk (written acknowledgment in 24 hours; resolution target 5 business days).
  * Level 2: Regional Credit Ombudsman at ombudsman@apexnationalbank.example (resolution target 10 business days).
  * Level 3: External Banking Regulatory Ombudsman if unresolved after 30 calendar days from initial complaint.""",
    },
]


def get_full_document_text() -> str:
    """Return the complete 3-page document concatenated with clear page dividers."""
    return "\n\n" + ("\n\n" + "=" * 72 + "\n\n").join(
        page["content"] for page in LOAN_DOCUMENT_PAGES
    )
