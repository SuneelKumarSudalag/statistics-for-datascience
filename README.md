# Statistics for Data Science
---

## Table of Contents

1. [What is Statistics?](#what-is-statistics)
2. [Why Statistics Matters for Data Science](#why-statistics-matters-for-data-science)
3. [Types of Data](#types-of-data)
4. [Descriptive Statistics](#descriptive-statistics)
5. [Probability Fundamentals](#probability-fundamentals)
6. [Probability Distributions](#probability-distributions)
7. [Sampling and Central Limit Theorem](#sampling-and-central-limit-theorem)
8. [Confidence Intervals](#confidence-intervals)
9. [Hypothesis Testing](#hypothesis-testing)
10. [Correlation and Covariance](#correlation-and-covariance)
11. [Regression Analysis](#regression-analysis)
12. [Statistics in Machine Learning](#statistics-in-machine-learning)
13. [Real-World Applications](#real-world-applications)
14. [Common Mistakes to Avoid](#common-mistakes-to-avoid)
15. [Python for Statistics](#python-for-statistics)

---

## What is Statistics?

### Simple Definition

Statistics is the science of **collecting**, **summarizing**, and **analyzing** data to discover patterns and make informed decisions under uncertainty.

Think of it this way:
- You have lots of data points
- You want to understand what they're telling you
- Statistics is the toolkit for extracting meaning

### Statistics vs. Probability

These terms are often confused:

- **Probability**: "If we flip a fair coin, what's the chance of heads?" (Theory-based, before data)
- **Statistics**: "We flipped a coin 100 times and got 55 heads. Is the coin fair?" (Data-based, after data)

**Key difference**: Probability predicts; statistics analyzes what already happened.

### Real-Life Example

**Scenario**: A company wants to know if their new website improves conversions.

- **Without statistics**: "We improved conversion from 2% to 2.1%. Great!"
- **With statistics**: "The improvement could just be random variation. We need 10,000 visitors to be confident this is real. Currently with 1,000 visitors, we can't be sure."

---

## Why Statistics Matters for Data Science

### 1. Decision Making Under Uncertainty

Data scientists don't always have perfect information.

**Example**: Netflix decides whether to renew a show based on viewer data. They see:
- 50,000 viewers watched the season
- Average rating: 7.8/10
- Cost to produce next season: $5M
- Expected revenue if renewed: $8M

Statistics helps answer: "Are we confident this will make money?"

### 2. Distinguishing Signal from Noise

Real-world data is messy.

**Example**: Stock price goes up 2% today.
- Signal: Market improved
- Noise: Random daily fluctuation

Statistics tells you which is more likely.

### 3. Testing Ideas Rigorously

**Example**: A/B testing in e-commerce
- Website version A: 2.1% conversion rate (1,000 visitors)
- Website version B: 2.3% conversion rate (1,000 visitors)

Is B actually better? Statistics tells you whether the difference is real or just random chance.

### 4. Quantifying Uncertainty

Every prediction has uncertainty.

**Example**: Weather forecast says "70% chance of rain tomorrow"

This communicates uncertainty. Statistics lets you quantify how confident you are in predictions.

### 5. Finding Relationships in Data

**Example**: Do older customers spend more?

Statistics helps you:
- Measure the relationship strength
- Know if it's statistically significant
- Account for confounding factors (maybe older customers have more income)

---

## Types of Data

Understanding your data type is crucial for choosing the right statistical methods.

### 1. Categorical Data

Data that represents categories or groups. Can't do math on it directly.

**Types**:
- **Nominal**: No ordering (car color: red, blue, green)
- **Ordinal**: Has ordering (satisfaction: poor, good, excellent)

**Examples**:
- Product category (Electronics, Clothing, Home)
- Customer segment (Premium, Standard, Basic)
- Satisfaction level (Very Unsatisfied, Unsatisfied, Neutral, Satisfied, Very Satisfied)

**Analysis**: Count frequencies, use chi-square tests

---

### 2. Numerical (Quantitative) Data

Numbers that you can do math on.

**Types**:
- **Discrete**: Whole numbers only (count of items)
- **Continuous**: Any decimal value (temperature, weight, time)

**Examples**:
- Revenue (continuous): $1,234.56
- Customer age (discrete): 25 years
- Product rating (discrete): 1-5 stars
- Time spent on website (continuous): 127.3 seconds

**Analysis**: Use mean, standard deviation, correlation

---

### 3. Time Series Data

Data with time as a key dimension. Values are collected over time.

**Examples**:
- Daily website traffic
- Monthly sales
- Stock prices every hour
- Customer behavior over months

**Important**: Order matters! Today's value often depends on yesterday's value.

---

### Data Type Affects Analysis

| Data Type              | Operations              | Examples         | Statistics                     |
|------------------------|-------------------------|------------------|--------------------------------|
| Categorical            | Count, percentage       | Product type     | Chi-square, contingency tables |
| Numerical (Discrete)   | All math operations     | Number of clicks | Mean, SD, t-test               |
| Numerical (Continuous) | All math operations     | Revenue, weight  | Correlation, regression        |
| Time Series            | All + time dependencies | Stock prices     | ARIMA, exponential smoothing   |

---

## Descriptive Statistics

Descriptive statistics **summarize** data. They answer: "What does this data look like?"

Real-world example: A product manager reviews daily sales summary statistics (mean, median, and IQR) to decide whether a recent promotion is working.

### Central Tendency: Mean, Median, Mode

These answer: "What's the typical value?"

#### Mean (Average)

**Formula**: Add all values, divide by count

```
Mean = (Value₁ + Value₂ + ... + Valueₙ) / n
```

**Example**: Customer spending
- Data: $10, $15, $20, $25, $30
- Mean: ($10+$15+$20+$25+$30) / 5 = $100 / 5 = $20

**Real-world use**: Average customer lifetime value

**Strengths**: Uses all data
**Weaknesses**: Affected by outliers


---

#### Median

**Definition**: The middle value when data is sorted

**Example**: Same spending data sorted
- Data: $10, $15, $20, $25, $30
- Median: $20 (middle value)

With outlier:
- Data: $10, $15, $20, $25, $1M
- Median: $20 (still in the middle!)

**Strengths**: Not affected by outliers
**Weaknesses**: Doesn't use all data information

---

#### Mode

**Definition**: The most frequently occurring value

**Example**: Customer age groups
- Data: 25, 25, 25, 30, 35, 35, 40
- Mode: 25 (appears 3 times)

**Strengths**: Good for categorical data
**Weaknesses**: Not useful if all values are unique

---

#### When to Use Each

| Metric     | When to Use                                    | Example                    |
|------------|------------------------------------------------|----------------------------|
| **Mean**   | Numerical data, normal distribution            | Average website load time  |
| **Median** | Data with outliers, skewed distributions       | House prices               |
| **Mode**   | Categorical data, finding most common          | Most popular product color |


---

### Spread / Variability: Range, Variance, Standard Deviation, IQR

These answer: "How spread out is the data?" or "How much variability exists?"

#### Range

**Formula**: Maximum - Minimum

```
Range = Max Value - Min Value
```

**Example**: Website load times
- Data: 0.5s, 1.2s, 2.1s, 2.8s, 5.0s
- Range: 5.0 - 0.5 = 4.5 seconds

**Weakness**: Only looks at extremes, ignores everything in between

---

#### Variance

**Definition**: Average of squared differences from the mean

**Formula**:
```
Variance = Σ(Xᵢ - Mean)² / n
```

**Example**: Test scores
- Data: 70, 75, 80, 85, 90
- Mean: 80
- Differences from mean: -10, -5, 0, 5, 10
- Squared differences: 100, 25, 0, 25, 100
- Variance: (100+25+0+25+100) / 5 = 50

**Interpretation**: Average squared distance from mean

**Problem**: Squared units are hard to interpret

---

#### Standard Deviation

**Definition**: Square root of variance (brings it back to original units)

**Formula**:
```
Standard Deviation = √Variance
```

**Example**: Using variance example above
- Variance: 50
- Standard Deviation: √50 = 7.07

**Interpretation**: On average, scores are 7.07 points away from the mean (80)

**Real-world use**: 
- Quality control: "Our widgets should be 100cm ± 2cm (mean ± SD)"
- Performance monitoring: "Average load time: 2 seconds ± 0.5 seconds"

**Key Insight - 68-95-99.7 Rule**:
If data is normally distributed:
- 68% of data within 1 SD of mean
- 95% of data within 2 SD of mean
- 99.7% of data within 3 SD of mean

**Example**: Customer spending
- Mean: $100
- SD: $20
- 68% of customers spend between $80-$120
- 95% spend between $60-$140

---

#### Interquartile Range (IQR)

**Definition**: Range of the middle 50% of data

**How to find**:
1. Sort data
2. Find Q1 (25th percentile) - value where 25% are below
3. Find Q3 (75th percentile) - value where 75% are below
4. IQR = Q3 - Q1

**Example**: Customer ages
- Data (sorted): 20, 22, 25, 28, 30, 35, 40, 45, 50, 55, 60
- Q1 (25%): 25
- Q3 (75%): 50
- IQR: 50 - 25 = 25

**Interpretation**: Middle 50% of customers are ages 25-50

**Used for**: Finding outliers
- Outlier threshold: Values below Q1 - 1.5×IQR or above Q3 + 1.5×IQR

**Example**: Using age data above
- Q1 - 1.5×IQR = 25 - 1.5(25) = -12.5
- Q3 + 1.5×IQR = 50 + 1.5(25) = 87.5
- Any age below -12.5 or above 87.5 is an outlier
- In this case, no outliers exist

**Real-world use**: Detecting fraudulent transactions, data quality checks

---

### Shape of a Distribution

How the data is organized visually.

#### Skewness

**Definition**: Is the distribution lopsided?

**Types**:

**Symmetric (No Skew)**:
```
     |
   | | |
 | | | | |
| | | | | |
   Mean = Median = Mode
```

**Right Skew (Positive Skew)**:
```
     |
     | |
     | | |
     | | | |
     | | | | | | |
   Mean > Median > Mode
```
- Tail extends to the right
- A few very high values pull the mean up
- Example: Salaries (most people earn moderate; few earn very high)

**Left Skew (Negative Skew)**:
```
   | | | | | | |
     | | | |
     | | |
     | |
     |
   Mean < Median < Mode
```
- Tail extends to the left
- A few very low values pull mean down
- Example: Exam scores (most students do well; a few do poorly)

**Real-world example**:
- Income distribution: Right skewed (most earn $30-50K, few earn millions)
- Test scores: Left skewed (most students do well, few fail)

**Why it matters**: 
- For right-skewed data, use median not mean
- Affects which statistical tests to use

---

#### Kurtosis

**Definition**: Are the tails of the distribution fat or thin?

**Types**:

**High Kurtosis (Leptokurtic)**:
- Sharp peak, fat tails
- Extreme values are more common
- Example: Stock price returns (crashes happen!)

**Low Kurtosis (Platykurtic)**:
- Flat peak, thin tails
- Fewer extreme values
- Example: Uniform distribution (all values equally likely)

**Why it matters**: Affects risk assessment. High kurtosis data has more unexpected extreme events.

---

### Code Example: Descriptive Statistics

```python
import pandas as pd
import numpy as np

# Sample data: customer spending
data = [10, 15, 20, 25, 30, 50, 100]  # Notice: 100 is an outlier

# Calculate descriptive statistics
mean = np.mean(data)  # 35.71
median = np.median(data)  # 25
mode = pd.Series(data).mode()[0]  # No mode (all unique)

std_dev = np.std(data)  # 31.91
variance = np.var(data)  # 1018.33

# Using pandas (easier)
df = pd.DataFrame({'spending': data})
print(df.describe())
# Shows: count, mean, std, min, 25%, 50%, 75%, max
```

**Output**:
```
count      7.00
mean      35.71
std       31.91
min       10.00
25%       17.50
50%       25.00
75%       40.00
max      100.00
```

---

## Probability Fundamentals

Probability answers: "What's the chance of something happening?"

Real-world example: A fraud analyst estimates the probability a transaction is fraudulent based on past labeled transactions.

### Basic Concepts

#### Probability Scale

Probability ranges from 0 to 1 (or 0% to 100%):
- **0**: Impossible (will never happen)
- **0.5**: Equally likely (50-50 chance)
- **1**: Certain (will definitely happen)

**Examples**:
- Probability of coin heads: 0.5
- Probability of rolling a 6 on fair die: 1/6 ≈ 0.167
- Probability of picking a red ball from 3 red, 2 blue: 3/5 = 0.6

---

#### Independent vs. Dependent Events

**Independent Events**: One event doesn't affect another

Example: Coin flips
- Flip 1 results in heads
- Flip 2 has same 50% chance of heads (not affected by flip 1)

**Formula**: P(A and B) = P(A) × P(B)

Example: Two coin flips both heads = 0.5 × 0.5 = 0.25

---

**Dependent Events**: One event affects another

Example: Drawing cards without replacement
- First draw: Any card has 1/52 chance
- Second draw: Only 51 cards left, so probability changes

**Real-world**: Customer purchase behavior
- If customer bought once, more likely to buy again (dependent)

---

### Conditional Probability

**Definition**: Probability of event A, given that event B already happened

**Formula**: 
```
P(A|B) = P(A and B) / P(B)
```

**Real-world example**: Email filtering

- P(Email is spam) = 0.4 (40% of emails are spam)
- P(Contains word "FREE") = 0.1 (10% of emails contain "FREE")
- P(Contains "FREE" AND is spam) = 0.08

If an email contains "FREE", what's probability it's spam?
```
P(Spam | "FREE") = P(Spam and "FREE") / P("FREE")
                 = 0.08 / 0.1 = 0.8 = 80%
```

**Interpretation**: If email contains "FREE", it's 80% likely to be spam (much higher than base rate of 40%)

---

### Bayes' Theorem

One of the most important concepts in statistics and data science.

**Formula**:
```
P(A|B) = P(B|A) × P(A) / P(B)
```

**Where**:
- P(A|B) = Probability of A given B (what we want to find)
- P(B|A) = Probability of B given A
- P(A) = Prior (initial belief)
- P(B) = Total probability of B

**Real-world example**: Medical testing

Scenario: You take a COVID test. It's 95% accurate.
- If you have COVID: 95% chance test says positive (true positive rate)
- If you don't have COVID: 95% chance test says negative (true negative rate)

Test result: POSITIVE

Question: Do you actually have COVID?

**First thought**: 95% accurate, so 95% chance I have it.

**Reality**: Need to consider base rate (how many people in population have COVID)

Assume:
- Only 1% of population has COVID
- You test positive
- Test is 95% accurate

Using Bayes:
```
P(COVID | Positive) = P(Positive | COVID) × P(COVID) / P(Positive)
```

Breaking it down:
- P(COVID) = 0.01 (1% have it)
- P(Positive | COVID) = 0.95 (95% accurate if you have it)
- P(Positive | No COVID) = 0.05 (5% false positives if you don't)
      - P(Positive) = P(Positive | COVID) × P(COVID) + P(Positive | No COVID) × P(No COVID)
         = 0.95 × 0.01 + 0.05 × 0.99
         = 0.0095 + 0.0495 = 0.059

P(COVID | Positive) = (0.95 × 0.01) / 0.059 = 0.0095 / 0.059 ≈ 0.16 = 16%

**Surprising finding**: Even with a positive test, you only have ~16% chance of having COVID!

Why? The base rate is very low (1%), so most positive tests are false alarms.

**Data science implication**: When building models, account for class imbalance (like rare events)

---

## Probability Distributions

A probability distribution describes the likelihood of different outcomes.

Real-world example: An operations team models daily server requests with a distribution to provision capacity.

### Normal Distribution (Gaussian Distribution)

The most important distribution in statistics.

**Characteristics**:
- Bell curve shape
- Symmetric around the mean
- Defined by mean (μ) and standard deviation (σ)
- 68% of data within 1 SD, 95% within 2 SD, 99.7% within 3 SD

**Formula**:
```
f(x) = (1 / (σ√(2π))) × e^(-(x-μ)²/(2σ²))
```

**Visual**:
```
                |
              | | |
            | | | | |
          | | | | | | |
        | | | | | | | | |
      | | | | | | | | | | |
    | | | | | | | | | | | | |
   μ-3σ  μ-2σ  μ-σ   μ   μ+σ  μ+2σ μ+3σ
```

**Real-world examples**:
- Heights: Most people average height, fewer very tall/short
- IQ scores: Mean 100, SD 15
- Test scores: Can be approximately normal

**Why it matters**: 
- Many statistical tests assume normal distribution
- Central Limit Theorem (explained later) shows many things are normally distributed
- Makes predictions easier

---

### Binomial Distribution

Used when you have:
- Fixed number of trials (n)
- Each trial has 2 outcomes (success/failure)
- Each trial has same probability (p)

**Example**: Coin flips
- 10 flips (n=10)
- Success = heads (p=0.5)
- Question: What's probability of getting exactly 6 heads?

**Formula**:
```
P(X=k) = C(n,k) × p^k × (1-p)^(n-k)
```

Where C(n,k) = "n choose k" = combinations

**Real-world examples**:
- Website conversions: 1000 visitors (n), 2% conversion rate (p), how many conversions?
- Quality control: 100 products (n), 1% defect rate (p), how many defects?
- Customer retention: 500 customers (n), 80% renewal rate (p), how many renew?

**Example - E-commerce conversion**:
- 1000 daily visitors
- 2% click "Buy Now"
- What's probability of exactly 15-25 conversions?

Binomial distribution answers this!

**Visual** (10 coin flips):
```
  |
  |     *
  |   * * *
  | * * * * *
  |   * * * *
  |___________
  0 2 4 6 8 10
  (number of heads)
```

---

### Poisson Distribution

Used when you count events happening in a fixed time/space.

**Characteristics**:
- Events are rare (low probability)
- Events happen independently
- Average rate is constant

**Example**: Website crashes
- On average, 2 crashes per month
- Question: Probability of exactly 3 crashes next month?

**Formula**:
```
P(X=k) = (λ^k × e^-λ) / k!
```

Where λ = average rate

**Real-world examples**:
- Customer support tickets per day
- Server errors per hour
- Car accidents at intersection per week
- Emails received per hour

**Real example - Call center**:
- Call center receives 20 calls per hour on average
- What's probability of receiving 25 calls in one hour?

Poisson distribution answers this!

**When to use**:
- Binomial: Fixed number of trials with two outcomes per trial, and a constant success probability `p` for each trial.
- Poisson: Counting events in a fixed interval (time or space), especially when events are rare and independent; it approximates a binomial when `n` is large and `p` is small.

---

### Exponential Distribution

Time between events (continuous version of Poisson).

**Example**: 
- Customer support gets 2 tickets per hour on average
- How long until next ticket arrives?

**Real-world examples**:
- Time between website page loads
- Time until equipment failure
- Time between customer transactions

**Visual** (decreasing over time):
```
|
|*
|  *
|    *
|      *
|        *
|          *
|________________
```

Higher probability of event happening soon; decreases over time.

---

## Sampling and Central Limit Theorem

One of the most powerful concepts in statistics!

Real-world example: A pollster takes repeated random samples of voters and uses the distribution of sample means to estimate election support.

### Sampling

**Why sample instead of surveying everyone?**

- Too expensive to survey all customers
- Takes too long
- Population might be infinite

**Example**: Netflix wants to know average rating for new show
- They can't ask all 250 million subscribers
- They sample 10,000 subscribers
- Use sample statistics to estimate population statistics

### Sampling Bias

Sampling can introduce errors if not done carefully.

**Example - Bad Sampling**:
- Question: "How satisfied are customers?"
- Method: Survey only through website
- Problem: Unhappy customers might not visit website (bias!)

**Example - Good Sampling**:
- Method: Random sample via email to all customers
- Better: Eliminates the bias

**Types of bias**:
- Selection bias: Certain groups over/under-represented
- Response bias: Some groups more likely to respond
- Non-response bias: People who don't respond differ from those who do

---

### Central Limit Theorem (CLT)

**The Most Important Theorem in Statistics**

**Statement**: If you take many samples and calculate their means, the distribution of those means will be approximately normal, regardless of the original population distribution.

**Simple example**:

Imagine you have a weird distribution (not normal):
```
*
* *
* * *
* * * * * * *
(looks nothing like bell curve)
```

Now:
1. Take sample 1, calculate mean = 50
2. Take sample 2, calculate mean = 52
3. Take sample 3, calculate mean = 49
4. ... repeat 1000 times ...

Plot the 1000 means:
```
      |
    | | |
  | | | | |
| | | | | | |
(looks like bell curve!)
```

**Why it matters**:
- Allows us to make predictions about population from sample
- Makes hypothesis testing possible
- Works even if original data isn't normal!

**Real-world example**:
- Actual customer spending: Highly skewed (some spend huge amounts)
- Sample of 100 customers: Average spending = $150
- With CLT: Can confidently say population mean is close to $150
- Even though raw data is very skewed!

**Key insight**: Larger sample size → More confident estimate

---

## Confidence Intervals

**Definition**: A range of values where we believe the true population parameter lies.

Real-world example: A clinical trial reports a 95% confidence interval for the treatment effect to communicate uncertainty to regulators.

**Example**: 
- Sample of 100 customers
- Average spending: $150
- 95% confidence interval: $140 - $160

**Interpretation**: We're 95% confident that true population mean is between $140-$160.

### Confidence Level

Common confidence levels:
- 90%: Less confident, narrower interval
- 95%: Most common, moderate interval
- 99%: Very confident, wider interval

**Tradeoff**: 
- Higher confidence → Wider interval (less precise)
- Lower confidence → Narrower interval (more precise)

**Visual**:
```
90% CI:  ============ (narrow)
95% CI:  ===================== (medium)
99% CI:  ============================== (wide)
         |
         True Population Mean (usually unknown)
```

### Calculating Confidence Intervals

**Formula** (for means):
```
CI = Sample Mean ± (Critical Value × Standard Error)
```

**Where**:
- Critical Value: Based on confidence level (1.96 for 95% confidence)
- Standard Error: SE = Sample SD / √n

**Example**:
- Sample mean: $150
- Sample SD: $50
- Sample size: 100

Standard Error = 50 / √100 = 50 / 10 = 5

95% CI = 150 ± (1.96 × 5) = 150 ± 9.8 = [140.2, 159.8]

**Interpretation**: 95% confident true mean is between $140.20-$159.80

### Margin of Error

**Definition**: The range around sample statistic

In above example: Margin of Error = 9.8

**How to reduce margin of error?**
1. Increase sample size (√n in denominator gets bigger)
2. Reduce variability (but harder to control)
3. Lower confidence level (but less confident)

**Real-world implication**:
- With 100 customers: Margin = $9.80
- With 400 customers: Margin = $4.90 (2× smaller!)
- With 900 customers: Margin = $3.27 (3× smaller!)

Shows why larger samples are better!

---

### Code Example: Confidence Intervals

```python
import numpy as np
from scipy import stats

# Sample spending data
spending = [100, 150, 120, 180, 110, 200, 95, 140, 165, 125]

# Calculate confidence interval
mean = np.mean(spending)  # 138.5
se = stats.sem(spending)  # Standard error

# 95% confidence interval
ci = stats.t.interval(0.95, len(spending)-1, loc=mean, scale=se)
print(f"95% CI: ${ci[0]:.2f} - ${ci[1]:.2f}")
# Output: 95% CI: $108.34 - $168.66

# Interpretation: 95% confident true mean is between $108.34-$168.66
```

---

## Hypothesis Testing

**Definition**: A method to test a claim about a population using sample data.

Real-world example: An e-commerce team tests whether a new checkout flow increases conversion versus the current flow.

### Basic Concept

You start with two hypotheses:

**Null Hypothesis (H₀)**: "Nothing interesting is happening"
- Default assumption
- What you try to disprove

**Alternative Hypothesis (H₁ or Hₐ)**: "Something interesting IS happening"
- What you're trying to prove

**Example**: Testing if a new website improves conversion rate

H₀: New website has same conversion rate as old (no improvement)
H₁: New website has different conversion rate (there IS improvement)

### The Testing Process

**Step 1: Set Significance Level (α)**

Usually α = 0.05 (5% threshold)

Meaning: If probability of observing data (assuming H₀) is less than 5%, reject H₀

**Step 2: Collect Sample Data**

Test the new website with 1000 visitors

**Step 3: Calculate Test Statistic**

Example: t-statistic or z-statistic

Measures: How different is sample from H₀?

**Step 4: Calculate P-value**

P-value = Probability of seeing this data (or more extreme) if H₀ is true

**Step 5: Make Decision**

- If p-value < α: Reject H₀ (evidence for H₁)
- If p-value ≥ α: Fail to reject H₀ (not enough evidence)

---

### P-value: The Most Misunderstood Concept

**Common Misconception**: "P-value is probability H₀ is true"

**Actually**: "P-value is probability of observing this data if H₀ were true"

**Example**: 
- You test a drug
- P-value = 0.03

**Misunderstanding**: "Only 3% chance the drug doesn't work"

**Correct interpretation**: "If the drug doesn't work, there's a 3% chance we'd see data this extreme just by random chance"

**Real-world example**:
- You test if customers from City A spend more than City B
- Sample: City A avg = $150, City B avg = $140
- P-value = 0.04

**Interpretation**: If there's truly NO difference between cities, only 4% chance we'd see this difference just by random luck.

Since 4% < 5% (α), we reject H₀ and say "there IS a difference" (but with 5% error rate)

---

### Types of Errors

Two ways to be wrong:

**Type I Error (False Positive)**
- Reject H₀ when it's actually true
- "Crying wolf" - saying there's a difference when there isn't
- Probability = α (usually 5%)
- Example: Saying website B is better when it's actually the same

**Type II Error (False Negative)**
- Fail to reject H₀ when it's actually false
- Missing real effect
- Probability = β (usually 10-20%)
- Example: Saying website B is same when it's actually better

**Tradeoff**: 
- Lower α → Lower Type I, higher Type II
- Higher α → Higher Type I, lower Type II
- Often choose α=0.05 as compromise

---

### Common Statistical Tests

| Test | Use When | Example |
|------|----------|---------|
| **T-test** | Comparing means of 2 groups | Is avg spending same between Men/Women? |
| **ANOVA** | Comparing means of 3+ groups | Is avg spending same across 4 regions? |
| **Chi-square** | Comparing categorical data | Is product preference independent of age? |
| **Correlation** | Testing if 2 variables related | Does study time correlate with grades? |

---

### A/B Testing (Most Common in Data Science)

**Definition**: Randomly split users into two groups, give them different experiences, compare results.

**Real-world example**: E-commerce site tests checkout flow

**Setup**:
- Group A (Control): Current checkout (5 steps)
- Group B (Treatment): New checkout (2 steps)
- Randomly assign visitors

**Metric**: Conversion rate (% who complete purchase)

**Results**:
- Group A: 2.0% (100 conversions out of 5000)
- Group B: 2.3% (115 conversions out of 5000)

**Question**: Is 2.3% truly better or just random?

**Hypothesis test**:
- H₀: Conversion rates are equal
- H₁: Conversion rates are different
- Run statistical test...
- P-value = 0.23

**Decision**: Since 0.23 > 0.05, fail to reject H₀

**Conclusion**: Not enough evidence that new checkout is better (could be random variation)

**Note**: Even though 2.3% > 2.0%, we can't be confident in the difference with current sample size.

**Real-world implication**: Continue testing with more visitors to increase statistical power.

---

### Statistical Significance vs. Practical Significance

**Statistical Significance**: Mathematically proven (p < 0.05)

**Practical Significance**: Actually matters in real life

**Example**: Website speed improvement
- Old: 2.001 seconds
- New: 2.000 seconds
- Difference: 0.001 seconds

**Statistical test**: P-value < 0.001 (HIGHLY significant!)

**Practical significance**: 1 millisecond doesn't matter to users

**Lesson**: Always consider both statistical AND practical significance.

---

## Correlation and Covariance

Measures how two variables move together.

Real-world example: A marketing analyst checks correlation between ad spend and website signups to prioritize channels.

### Covariance

**Definition**: Average of products of deviations from means

**Formula**:
```
Cov(X,Y) = Σ(Xᵢ - X̄)(Yᵢ - Ȳ) / n
```

**Interpretation**:
- Positive: Variables move together
- Negative: Variables move opposite
- Zero: No linear relationship

**Problem**: Scale-dependent (hard to interpret)

**Example**: Does study time relate to exam score?

Data:
```
Student | Study Hours | Exam Score
--------|-------------|----------
1       | 2           | 60
2       | 3           | 70
3       | 4           | 80
4       | 5           | 85
```

Covariance: Positive (more study → higher score)

But hard to interpret: "Is 5.5 high or low?"

---

### Correlation (Pearson's r)

**Definition**: Standardized version of covariance

**Formula**:
```
r = Cov(X,Y) / (SD_X × SD_Y)
```

**Range**: -1 to 1

**Interpretation**:
- **r = 1**: Perfect positive correlation (X increases, Y increases exactly)
- **r = 0.7**: Strong positive correlation
- **r = 0**: No correlation
- **r = -0.7**: Strong negative correlation
- **r = -1**: Perfect negative correlation

**Visual Examples**:

r = 1 (Perfect positive):
```
    *
   *
  *
 *
*
```

r = 0.7 (Strong positive):
```
    *
   * *
  * * *
 * *  *
*
```

r = 0 (No correlation):
```
  * * *
 * * * *
* * * * *
```

r = -0.7 (Strong negative):
```
*
 * *
  * * *
   * *
    *
```

---

### Real-world Examples

**Strong positive correlation (0.8+)**:
- Temperature and ice cream sales
- Years of experience and salary
- Study hours and exam grades

**Strong negative correlation (-0.8 or less)**:
- Price and demand for most products
- Exercise and body weight
- Depression and happiness

**No correlation (near 0)**:
- Shoe size and IQ
- Random stock prices
- Birthday month and salary

---

### Important: Correlation ≠ Causation

**Classic example**: Ice cream sales and drowning deaths

Correlation: 0.8 (strong positive)

Causation? NO!

Real relationship: Both increase in summer (temperature is the common cause)

**Why it matters**: 
- Just because X and Y correlate doesn't mean X causes Y
- Many confounding variables could explain the relationship
- Common mistake in data science analysis!

**Steps to suggest causation**:
1. Find correlation
2. Establish time order (X happens before Y)
3. Rule out alternative explanations
4. Ideally: Experimental design (not just observational)

---

### Code Example: Correlation

```python
import pandas as pd
import numpy as np
from scipy.stats import pearsonr

# Sample data: study hours vs. exam scores
study_hours = [2, 3, 4, 5, 6, 7, 8]
exam_scores = [60, 65, 75, 80, 85, 90, 95]

# Calculate correlation
correlation, p_value = pearsonr(study_hours, exam_scores)

print(f"Correlation: {correlation:.3f}")  # 0.992 (very strong!)
print(f"P-value: {p_value:.4f}")  # < 0.001 (statistically significant)

# Using pandas
df = pd.DataFrame({
    'study_hours': study_hours,
    'exam_scores': exam_scores
})

correlation_matrix = df.corr()
print(correlation_matrix)
```

---

## Regression Analysis

**Definition**: Predicting one variable (Y) based on another (X).

Real-world example: A real-estate firm predicts house prices using regression on square footage, age, and neighborhood features.

### Simple Linear Regression

**Formula**:
```
Y = a + b*X

Where:
a = intercept (Y value when X=0)
b = slope (how much Y changes per unit X)
```

**Example**: Predicting house price based on size

Data:
```
Size (sq ft) | Price ($)
-------------|----------
1000         | 200,000
1500         | 275,000
2000         | 350,000
2500         | 425,000
```

Regression line:
```
Price = 50,000 + 150*Size
```

**Interpretation**:
- Intercept (50,000): Base price regardless of size
- Slope (150): Each additional sq ft adds $150 to price

**Predictions**:
- 2200 sq ft house: 50,000 + 150*2200 = $380,000

---

### Multiple Regression

Use multiple variables to predict Y.

**Formula**:
```
Y = a + b₁*X₁ + b₂*X₂ + b₃*X₃ + ...
```

**Example**: Predicting house price using:
- X₁ = Size (sq ft)
- X₂ = Age (years)
- X₃ = Number of bedrooms

```
Price = 50,000 + 150*Size - 500*Age + 20,000*Bedrooms
```

**Interpretation**:
- Each sq ft adds $150
- Each year of age reduces price $500 (wear and tear)
- Each bedroom adds $20,000

**Real-world**: Used for complex predictions like salary, employee performance, customer lifetime value

---

### R-squared (R²)

**Definition**: How well does the model fit the data?

**Range**: 0 to 1 (or 0% to 100%)

**Interpretation**:
- R² = 0.95: Model explains 95% of variation
- R² = 0.70: Model explains 70% of variation
- R² = 0.40: Model explains 40% of variation

**Example**: Predicting exam scores from study hours
- If R² = 0.88: Study hours explain 88% of score variation
- Other 12% explained by: aptitude, sleep, prior knowledge, etc.

**General guideline**:
- 0.7-1.0: Strong
- 0.5-0.7: Moderate
- <0.5: Weak

---

### Residuals

**Definition**: Difference between actual and predicted values

**Formula**:
```
Residual = Actual Y - Predicted Y
```

**Example**: Using house price model
```
House 1:
  Actual price: $380,000
  Predicted: $375,000
  Residual: $5,000
```

**Why examine residuals?**
1. Check if model assumptions are met
2. Identify outliers
3. Spot patterns model missed

**Good residuals**: Randomly scattered around zero
**Bad residuals**: Systematic pattern (shows model is missing something)

---

## Statistics in Machine Learning

How statistics enables machine learning.

Real-world example: Data scientists use cross-validation to estimate model generalization before deploying a churn prediction model.

### Training vs. Test Sets

**Why split data?**
- Training set: Teach model
- Test set: Evaluate how well it generalizes

**Why not use training accuracy?**
- Model can memorize training data (overfitting)
- Need independent data to test true performance

**Example**: Building email spam detector
- 10,000 emails: 8,000 training + 2,000 test
- Train model on 8,000
- Evaluate on unseen 2,000
- If test accuracy (90%) << training accuracy (98%), model is overfitting

---

### Statistical Significance of Model Performance

**Question**: Is my 92% accuracy good?

**Answer**: Depends on baseline

**Example**: Predicting if customer will churn
- 90% don't churn, 10% do churn
- Naive model ("everyone stays"): 90% accuracy

Your model: 92% accuracy
- Improvement: 2 percentage points
- But is this significant?

Need statistical test to confirm improvement > random chance

---

### Bias-Variance Tradeoff

**High Bias (Underfitting)**:
- Model too simple
- Misses real patterns
- Poor training AND test performance

**High Variance (Overfitting)**:
- Model too complex
- Memorizes training data
- Good training, poor test performance

**Ideal**: Low bias AND low variance

**Statistical connection**: 
- Large sample size → reduces variance
- Right model complexity → reduces bias

---

### Cross-Validation

**Definition**: Evaluate model multiple times on different data splits

**Why?** Single train/test split can be lucky or unlucky

**K-Fold Cross-Validation**:
1. Split data into K pieces (k=5 common)
2. Train on K-1 pieces, test on 1
3. Repeat K times (each piece gets to be test set once)
4. Average the K results

**Example** (5-fold):
```
Fold 1: Train on [2,3,4,5], Test on [1] → 89% accuracy
Fold 2: Train on [1,3,4,5], Test on [2] → 91% accuracy
Fold 3: Train on [1,2,4,5], Test on [3] → 88% accuracy
Fold 4: Train on [1,2,3,5], Test on [4] → 92% accuracy
Fold 5: Train on [1,2,3,4], Test on [5] → 90% accuracy

Average: (89+91+88+92+90)/5 = 90% accuracy ± std dev
```

**Benefit**: More reliable performance estimate

---

## Real-World Applications

### Example 1: E-Commerce Conversion Optimization

**Problem**: Why don't more visitors convert to customers?

**Data Collected**:
- User demographics (age, country, device)
- Behavior (pages visited, time on site, clicks)
- Conversion (bought or not)

**Statistical Analysis**:
1. **Correlation**: Which factors correlate with purchase?
   - Device: Mobile users convert less (0.3 correlation vs 0.5 desktop)
   - Time on site: More time = more likely to buy (0.7 correlation)
   - Country: Some countries convert higher

2. **Hypothesis test**: 
   - Is mobile conversion rate truly different?
   - H₀: Mobile = Desktop conversion
   - P-value = 0.001 (YES, significant difference!)

3. **A/B Test**: 
   - Test mobile-optimized checkout
   - Original: 1.5% conversion
   - New: 1.8% conversion
   - P-value = 0.04 (significant improvement!)

**Actions Taken**:
- Improve mobile checkout experience
- Personalize for high-conversion countries
- Ensure site loads fast (time on site factor)

**Result**: Conversion increased from 2% to 2.3% (+15% improvement)
- Additional $500K annual revenue

---

### Example 2: Customer Churn Prediction

**Problem**: Why do customers leave?

**Data**:
- Customer tenure (months with company)
- Monthly spending
- Customer service tickets
- Contract type
- Churn (left or stayed)

**Statistical Analysis**:
1. **Descriptive stats**:
   - Churned customers: Avg tenure 8 months, avg spending $30/month
   - Retained customers: Avg tenure 24 months, avg spending $50/month

2. **Correlation**:
   - Tenure and churn: -0.8 (strong negative - longer stay → less churn)
   - Support tickets and churn: +0.6 (more tickets → more churn)
   - Spending and churn: -0.7 (higher spend → less churn)

3. **Regression model**:
   - Predict probability of churn
   - Factors: Tenure, spending, support tickets, contract type
   - Model accuracy: 85%

**Actions**:
- Identify high-churn-risk customers (model predictions)
- Offer retention incentives to at-risk customers
- Improve support quality (support correlated with churn)

**Result**: Reduced churn from 15% to 12% (+20% improvement)
- Saved $2M in annual revenue

---

### Example 3: Medical Diagnosis

**Problem**: Diagnose disease based on symptoms/tests

**Data**: 1000 patients with symptoms and final diagnosis

**Statistical Analysis**:
1. **Conditional probability** (using Bayes):
   - P(Disease | Symptom) calculated for each symptom combination

2. **Hypothesis testing**:
   - Is this symptom significantly more common in diseased patients?

3. **Model**: Logistic regression predicts diagnosis probability

**Application**: Doctor enters symptoms → model gives probability of disease

**Real example**: Spam filter uses similar logic
- P(Spam | Contains "FREE", Sender unknown, Links present)
- Based on historical patterns

---

### Example 4: A/B Testing in Marketing

**Problem**: Which ad creative gets better engagement?

**Experiment Setup**:
- 50,000 users randomly split
- Ad A (control): 25,000 users
- Ad B (treatment): 25,000 users
- Metric: Click-through rate (CTR)

**Results**:
- Ad A: 2.1% CTR (525 clicks)
- Ad B: 2.4% CTR (600 clicks)

**Question**: Is 2.4% truly better or random?

**Statistical Test**: Chi-square test
- H₀: CTR is equal
- P-value = 0.08

**Decision**: 0.08 > 0.05, fail to reject H₀

**Interpretation**: Not enough evidence that Ad B is better (need more data or accept 8% error rate)

**Option 1**: Run test longer (collect more data)
**Option 2**: Accept higher significance level (e.g., α=0.10)

---

## Common Mistakes to Avoid

### Mistake 1: P-hacking

**Definition**: Running many tests until you find "significant" results

**Example**: Test 100 different factors, some will have p < 0.05 just by chance!

**If you run 100 tests at α=0.05**:
- Expected false positives: 5 (just by random chance!)

**Fix**: 
- Pre-specify hypothesis before analyzing
- Correct for multiple tests (Bonferroni correction)
- Replicate findings with new data

---

### Mistake 2: Ignoring Confounding Variables

**Example**: "Coffee drinkers have more heart disease!"

Confound: Coffee drinkers are older (age causes disease)

**Fix**: Control for confounding variables in analysis

---

### Mistake 3: Small Sample Sizes

**Problem**: With n=10, estimates are unreliable

**Evidence**: Large confidence intervals, low statistical power

**Fix**: Calculate required sample size before collecting data

---

### Mistake 4: Ignoring Data Quality

**Problem**: "Garbage in, garbage out"

If data is:
- Biased
- Missing values
- Mislabeled
- Duplicates

Analysis is worthless

**Fix**: Spend time on data cleaning and validation

---

### Mistake 5: Over-interpreting Correlations

**"Variables X and Y correlate!"**

Does not mean:
- X causes Y
- Y causes X
- Relationship will continue

**Example**: Ice cream sales and shark attacks correlate
- Common cause: summer season

**Fix**: Think about mechanisms, don't assume causation

---

### Mistake 6: Ignoring Assumptions

Most statistical tests have assumptions:
- Normal distribution
- Equal variances
- Independence

Violating assumptions means results are invalid!

**Fix**: Test assumptions before running tests

---

### Mistake 7: Misunderstanding Statistical Significance

**"P-value = 0.05" means**:
- 5% probability of H₀ being true — incorrect interpretation
- 95% probability that the effect is real — incorrect interpretation

**Actually means**:
- 5% probability of this data IF H₀ is true

**Fix**: Read p-values carefully

---

## Python for Statistics

### Essential Libraries

**NumPy**: Numerical computations
```python
import numpy as np

data = np.array([1, 2, 3, 4, 5])
mean = np.mean(data)
std = np.std(data)
```

**Pandas**: Data manipulation
```python
import pandas as pd

df = pd.read_csv('data.csv')
df.describe()  # Summary statistics
df.corr()  # Correlation matrix
```

**SciPy**: Statistical tests
```python
from scipy import stats

# T-test
t_stat, p_value = stats.ttest_ind(group1, group2)

# Chi-square test
chi2, p_value = stats.chisquare([observed], [expected])
```

**Matplotlib/Seaborn**: Visualization
```python
import matplotlib.pyplot as plt
import seaborn as sns

# Distribution plot
sns.histplot(data, kde=True)

# Scatter with regression line
sns.regplot(x='x', y='y', data=df)
```

---

### Common Statistics Code Snippets

**Descriptive Statistics**:
```python
import pandas as pd

df = pd.read_csv('data.csv')
print(df.describe())  # Mean, median, std, min, max, percentiles
print(df['column'].skew())  # Skewness
print(df['column'].kurtosis())  # Kurtosis
```

**Correlation**:
```python
correlation_matrix = df.corr()
print(correlation_matrix)  # View correlations
# Or focus on one variable
print(df.corr()['target_variable'].sort_values(ascending=False))
```

**Hypothesis Test (T-test)**:
```python
from scipy.stats import ttest_ind

group1 = df[df['group'] == 'A']['value']
group2 = df[df['group'] == 'B']['value']

t_stat, p_value = ttest_ind(group1, group2)
print(f"T-statistic: {t_stat:.4f}")
print(f"P-value: {p_value:.4f}")

if p_value < 0.05:
    print("Significant difference between groups!")
else:
    print("No significant difference")
```

**Confidence Interval**:
```python
from scipy import stats
import numpy as np

data = df['column']
mean = np.mean(data)
se = stats.sem(data)  # Standard error

ci = stats.t.interval(0.95, len(data)-1, loc=mean, scale=se)
print(f"95% CI: {ci[0]:.2f} - {ci[1]:.2f}")
```

**Regression**:
```python
from sklearn.linear_model import LinearRegression
import numpy as np

X = df[['feature1', 'feature2']].values
y = df['target'].values

model = LinearRegression()
model.fit(X, y)

# Predictions
predictions = model.predict(X)

# R-squared
r_squared = model.score(X, y)
print(f"R-squared: {r_squared:.4f}")

# Coefficients
print(f"Intercept: {model.intercept_}")
print(f"Coefficients: {model.coef_}")
```

---

## Practice Problems — Solutions

Below are concise solutions and code snippets for the common practice problems referenced in the guide. These are templates you can run or adapt to your data.

1) Descriptive Statistics
- Task: Calculate mean, median, standard deviation for each numeric column.
- Solution (Python/pandas):

```python
import pandas as pd

# load data
df = pd.read_csv('data.csv')

# summary
print(df.describe(include='all'))

# per-column metrics
for col in df.select_dtypes(include=['number']).columns:
   print(col)
   print(' mean:', df[col].mean())
   print(' median:', df[col].median())
   print(' std:', df[col].std())
   print(' skew:', df[col].skew())
   print('---')
```

Interpretation: Use `describe()` for a quick overview and inspect mean vs median for skew; large std indicates high variability.

2) Correlation
- Task: Compute correlation matrix and identify strongest relationships.
- Solution (Python/pandas + seaborn):

```python
import seaborn as sns
import matplotlib.pyplot as plt

corr = df.corr()
print(corr)
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
plt.show()
```

Interpretation: Look for absolute correlation values near 1 (strong) or near 0 (weak). Remember correlation ≠ causation.

3) Hypothesis Test (difference of means)
- Task: Test whether two groups have different means (e.g., A vs B).
- Solution (two-sample t-test):

```python
from scipy.stats import ttest_ind

group1 = df[df['group']=='A']['value'].dropna()
group2 = df[df['group']=='B']['value'].dropna()

t_stat, p_value = ttest_ind(group1, group2, equal_var=False)
print('t=', t_stat, 'p=', p_value)

if p_value < 0.05:
   print('Reject H0: means differ')
else:
   print('Fail to reject H0: no evidence of difference')
```

Notes: Use `equal_var=False` for Welch's t-test when variances differ. Check assumptions (normality, independence) or use nonparametric tests.

4) A/B Test (difference in proportions)
- Task: Compare conversion rates between control and treatment.
- Solution (z-test for proportions):

```python
import numpy as np
from statsmodels.stats.proportion import proportions_ztest

# successes and sample sizes
successes = np.array([conv_A, conv_B])  # e.g., [100, 115]
nobs = np.array([n_A, n_B])            # e.g., [5000, 5000]

stat, pval = proportions_ztest(successes, nobs)
print('z=', stat, 'p=', pval)

if pval < 0.05:
   print('Significant difference in conversion rates')
else:
   print('No significant difference')
```

Interpretation: For two-sided test, small p-value suggests a real difference. Consider effect size and business significance.

5) Regression (model fit and residuals)
- Task: Fit a linear regression, report R² and inspect residuals.
- Solution (scikit-learn):

```python
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

X = df[['feature1','feature2']]  # replace with your features
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression().fit(X_train, y_train)
print('R^2 train:', model.score(X_train, y_train))
print('R^2 test:', model.score(X_test, y_test))

preds = model.predict(X_test)
residuals = y_test - preds
plt.scatter(preds, residuals)
plt.axhline(0, color='red')
plt.xlabel('Predicted')
plt.ylabel('Residuals')
plt.show()
```

Interpretation: Compare train vs test R² for overfitting; residuals should be approximately random around zero.

---



