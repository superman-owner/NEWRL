# 📑 Project Apeiron: Master Research Roadmap

**โครงสร้างแผนงานวิจัยและพัฒนาควอนต์ขั้นสูง (Institutional Quantitative Research Framework)**  
*จัดทำโดย: Axiom (Research Partner) ร่วมกับหัวหน้าทีมวิจัย*

---

## 🗺️ แผนผังภาพรวม 6 เสาหลักของงานวิจัย (6 Core Research Pillars)

```mermaid
flowchart TD
    P1["Phase 1: Meta-Regime Detection<br>(Causal TVTP-HMM & State Space)"] --> P2["Phase 2: Alpha Signal Generation<br>(StatArb, OU Process & Lead-Lag)"]
    P2 --> P3["Phase 3: Portfolio & Risk Optimization<br>(Fractional Kelly, CVaR & EVT)"]
    P1 --> P3
    P3 --> P4["Phase 4: Non-Euclidean & Graph Layer<br>(GNNs & Supply/Flow Networks)"]
    P4 --> P5["Phase 5: Falsification & Red Teaming<br>(CPCV, Deflated Sharpe, Synthetic Multiverse)"]
    P5 --> P6["Phase 6: Execution & Friction Engine<br>(Microstructure RL & Negative Spread)"]
```

---

## 📌 สรุปหัวข้อวิจัยทั้งหมด (Complete Research Topics)

### 🔹 Phase 1: Meta-Regime Detection (ระบบตรวจจับสภาวะตลาดอัจฉริยะ)
*เป้าหมาย: เป็นสมองส่วนกลาง (Meta-Controller) ควบคุมการเปิด-ปิดและปรับสัดส่วนกลยุทธ์ตามสภาวะตลาด*

* **1.1 Classical Hidden Markov Model (HMM):**
  * โครงสร้าง $K$-States (Bull Low-Vol, Bear High-Vol, Sideways/Chop)
  * การกระจายตัวแบบ Gaussian และ Student's-t Emission Distribution (รองรับ Fat-tails)
  * การฝึกโมเดลด้วย Baum-Welch (EM) และ Forward Filtering แบบ Real-time
* **1.2 Time-Varying Transition Probabilities (TVTP-HMM):**
  * พัฒนา Transition Matrix $A_{ij}(t)$ ให้แปรผันตามปัจจัยภายนอก (Exogenous Drivers)
  * ปัจจัย Causal Drivers:
    * *Net Liquidity Index / Fed Repo Dynamics*
    * *VIX Term Structure (VIX / VXV Ratio)*
    * *Hurst Exponent ($H_t$) & Fractal Dimension*
    * *Options 25-Delta Put/Call Skew & Crypto Funding Rates*
* **1.3 Causal State-Space Filtering:**
  * การสร้าง Structural Causal Model (SCM) แยกแยะความสัมพันธ์ลวงกับเหตุและผลจริง

---

### 🔹 Phase 2: Alpha Signal Generation (การสร้างเครื่องจักรผลิตสัญญาณ)
*เป้าหมาย: สร้างชุดกลยุทธ์ที่ครอบคลุมทุกสภาวะตลาด (All-Weather Alpha Engines)*

* **2.1 Statistical Arbitrage & Cointegration:**
  * Multivariate Johansen Test & Engle-Granger 2-Step Method
  * **Ornstein-Uhlenbeck (OU) Mean-Reversion Model:**
    $$dX_t = \theta (\mu - X_t)dt + \sigma dW_t$$
  * คำนวณ Optimal Holding Period ($\text{Half-Life} = \frac{\ln 2}{\theta}$) และจุด Trigger เปิด/ปิดสถานะ
* **2.2 Dynamic Hedge Ratio Estimation:**
  * เลิกใช้ OLS Regression คงที่ $\to$ ใช้ **Kalman Filter (State-Space Estimation)** เพื่ออัปเดตค่า Beta แบบ Real-time
* **2.3 Cross-Asset Lead-Lag & High-Dimensional Momentum:**
  * Information Flow ระหว่าง Underlying กับ Options/Futures
  * Time-Series Momentum (TSMOM) และ Cross-Sectional Momentum (CSMOM) ควบคุมด้วย Volatility Scaling

---

### 🔹 Phase 3: Mathematical Portfolio Optimization & Extreme Risk Engine
*เป้าหมาย: ป้องกันการล้างพอร์ตและเร่งผลตอบแทนแบบทบต้นสูงสุดในระยะยาว*

* **3.1 Position Sizing ด้วย Fractional Kelly Criterion:**
  $$f^* = \lambda \cdot \left( \frac{\mu - r}{\sigma^2} \right) \quad \text{โดย } 0 < \lambda \le 0.5 \text{ (Half-Kelly Safety)}$$
* **3.2 Risk Parity & Hierarchical Risk Parity (HRP):**
  * จัดสรรความเสี่ยงด้วย Graph Clustering (Tree-based allocation) เลี่ยงปัญหา Matrix Inversion ของ Markowitz
* **3.3 Tail-Risk & Extreme Value Theory (EVT):**
  * Generalized Pareto Distribution (GPD) สำหรับคำนวณ Tail Risk
  * Conditional Value at Risk ($\text{CVaR}_{\alpha}$) / Expected Shortfall แทน VaR ทั่วไป

---

### 🔹 Phase 4: Non-Euclidean & Graph Topology Layer
*เป้าหมาย: จับความสัมพันธ์ระดับโครงข่ายที่โมเดล Time Series มองไม่เห็น*

* **4.1 Graph Neural Networks (GNN) on Global Supply/Flow Networks:**
  * สร้าง Graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ เชื่อมโยงซัพพลายเชน, ผู้ถือหุ้น, และความเสี่ยงเครดิต
* **4.2 Topological Data Analysis (TDA):**
  * ใช้ Persistent Homology ตรวจจับ "ความเปราะบางของโครงสร้างตลาด (Market Fragility)" ก่อนเกิด Flash Crash

---

### 🔹 Phase 5: Falsification & Anti-Overfitting Protocol (Red Team Defense)
*เป้าหมาย: ทำลายโมเดลของตัวเองเพื่อกำจัดภาพลวงตาจากการทดสอบในอดีต (Data Snooping)*

* **5.1 Combinatorial Purged Cross-Validation (CPCV):**
  * แบ่ง Fold ข้อมูลแบบป้องกัน Leakage และ Purge ข้อมูลทาบทับ (No Lookahead Bias)
* **5.2 Deflated Sharpe Ratio (DSR):**
  * ปรับลดค่า Sharpe Ratio ตามจำนวนครั้งที่เคยทดลอง (Trials) เพื่อพิสูจน์ว่าเป็น "ฝีมือ" ไม่ใช่ "ความบังเอิญ"
* **5.3 Synthetic Multiverse Simulation (Generative Stress Testing):**
  * ใช้ Generative Diffusion/GAN จำลองวิกฤตเศรษฐกิจรูปแบบใหม่นับล้านเส้นทาง

---

### 🔹 Phase 6: Execution & Market Microstructure Layer
*เป้าหมาย: อุดรอยรั่วจากค่าธรรมเนียมและ Slippage*

* **6.1 Order Book Imbalance (OBI) & Microstructure Modeling:**
  * โมเดลจำลองคิวใน Limit Order Book (LOB) ด้วย Hawkes Process
* **6.2 Optimal Execution via Deep Reinforcement Learning:**
  * อัลกอริทึมส่ง Order ย่อยแบบ Smart Slicing (TWAP/VWAP ผสาน Game Theory) เพื่อดึง Spread คืน

---

## 🛠️ แผนการพัฒนา MVP แรก (Immediate Milestone: MVP Phase 1)

1. **สร้าง Data Pipeline:** ดึงข้อมูลราคา (OHLCV) + ข้อมูลทางสถิติ
2. **สร้าง Feature Extraction Engine:** คำนวณ Log Returns, Realized Volatility, Hurst Exponent
3. **สร้าง HMM Engine (3-State Model):** แยกแยะ Bull / Bear / Sideway
4. **สร้าง Dynamic Allocation Strategy:** ปรับการถือครองสินทรัพย์ตามความน่าจะเป็นของ Regime
5. **Backtest & Performance Metric Report:** เปรียบเทียบ Sharpe, Max Drawdown เทียบกับ Buy & Hold
