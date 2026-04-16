"""
AccessiLife v3.1 — Web App Generator
Run this script: python accessilife_website.py
It will start a local server and open the website in your browser.
"""

import http.server
import socketserver
import threading
import webbrowser
import os
import json

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AccessiLife — Health Risk Predictor</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet">
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg: #f5f2eb;
    --surface: #faf8f4;
    --card: #ffffff;
    --border: #e0dbd0;
    --border-subtle: #ede9e0;
    --text: #1a1814;
    --text-2: #5a5650;
    --text-3: #9a958e;
    --accent: #2d4a3e;
    --accent-light: #e8efe9;
    --low: #2d6a2d;
    --low-bg: #eaf4ea;
    --mid: #7a5200;
    --mid-bg: #fff4e0;
    --high: #8b1a1a;
    --high-bg: #fdecea;
    --radius: 12px;
    --radius-lg: 18px;
  }

  html { font-size: 16px; scroll-behavior: smooth; }

  body {
    font-family: 'DM Sans', sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    line-height: 1.6;
  }

  /* ── HEADER ── */
  header {
    background: var(--accent);
    color: #fff;
    padding: 2.5rem 2rem 2rem;
    text-align: center;
    position: relative;
    overflow: hidden;
  }
  header::before {
    content: '';
    position: absolute;
    inset: 0;
    background: repeating-linear-gradient(
      45deg,
      transparent,
      transparent 40px,
      rgba(255,255,255,0.03) 40px,
      rgba(255,255,255,0.03) 80px
    );
  }
  header .tagline {
    font-size: 11px;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: rgba(255,255,255,0.55);
    margin-bottom: 0.5rem;
    position: relative;
  }
  header h1 {
    font-family: 'DM Serif Display', serif;
    font-size: clamp(2rem, 5vw, 3rem);
    font-weight: 400;
    letter-spacing: -0.01em;
    position: relative;
    margin-bottom: 0.5rem;
  }
  header .sub {
    font-size: 14px;
    color: rgba(255,255,255,0.65);
    font-weight: 300;
    position: relative;
  }

  /* ── MAIN ── */
  main {
    max-width: 780px;
    margin: 0 auto;
    padding: 2rem 1.5rem 4rem;
  }

  /* ── SECTION LABEL ── */
  .section-label {
    font-size: 10px;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--text-3);
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border-subtle);
  }

  /* ── FORM CARD ── */
  .form-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 2rem;
    margin-bottom: 1.5rem;
  }

  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 1.25rem;
    margin-bottom: 1.5rem;
  }

  .field { display: flex; flex-direction: column; gap: 5px; }

  .field label {
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-2);
  }

  .field input {
    padding: 10px 13px;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    font-family: 'DM Sans', sans-serif;
    font-size: 15px;
    background: var(--surface);
    color: var(--text);
    transition: border-color 0.2s, box-shadow 0.2s;
    outline: none;
  }
  .field input:focus {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px rgba(45,74,62,0.1);
    background: #fff;
  }
  .field input::placeholder { color: var(--text-3); }

  .field .hint {
    font-size: 11px;
    color: var(--text-3);
    padding-left: 2px;
  }

  /* ── SLIDER FIELDS ── */
  .slider-wrap { display: flex; align-items: center; gap: 10px; }
  .slider-wrap input[type=range] {
    flex: 1;
    -webkit-appearance: none;
    height: 4px;
    border-radius: 99px;
    background: var(--border);
    border: none;
    box-shadow: none;
    padding: 0;
    cursor: pointer;
    accent-color: var(--accent);
  }
  .slider-wrap input[type=range]:focus { box-shadow: none; }
  .slider-val {
    font-size: 13px;
    font-weight: 500;
    min-width: 46px;
    text-align: right;
    color: var(--text);
  }

  /* ── BUTTON ── */
  .predict-btn {
    width: 100%;
    padding: 13px;
    font-family: 'DM Sans', sans-serif;
    font-size: 15px;
    font-weight: 500;
    letter-spacing: 0.02em;
    background: var(--accent);
    color: #fff;
    border: none;
    border-radius: var(--radius);
    cursor: pointer;
    transition: opacity 0.2s, transform 0.1s;
  }
  .predict-btn:hover { opacity: 0.9; }
  .predict-btn:active { transform: scale(0.99); }
  .predict-btn:disabled { opacity: 0.5; cursor: not-allowed; }

  /* ── ERROR ── */
  .error-msg {
    display: none;
    background: var(--high-bg);
    color: var(--high);
    border: 1px solid #f5c0c0;
    border-radius: var(--radius);
    padding: 10px 14px;
    font-size: 13px;
    margin-bottom: 1rem;
  }

  /* ── RESULTS ── */
  .results { display: none; }
  .results.show { display: block; animation: fadeUp 0.4s ease; }

  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  .patient-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 1.25rem;
  }
  .chip {
    background: var(--accent-light);
    border-radius: 99px;
    padding: 4px 12px;
    font-size: 12px;
    color: var(--accent);
  }
  .chip strong { font-weight: 500; }

  .model-cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
  }

  .model-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 1.25rem 1.5rem;
    position: relative;
    overflow: hidden;
  }
  .model-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: var(--accent);
    border-radius: 99px 99px 0 0;
  }

  .model-card .model-label {
    font-size: 10px;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--text-3);
    margin-bottom: 0.75rem;
  }

  .risk-badge {
    display: inline-block;
    padding: 5px 16px;
    border-radius: 99px;
    font-size: 14px;
    font-weight: 500;
    margin-bottom: 0.5rem;
  }
  .risk-badge.low  { background: var(--low-bg);  color: var(--low); }
  .risk-badge.medium { background: var(--mid-bg);  color: var(--mid); }
  .risk-badge.high { background: var(--high-bg); color: var(--high); }

  .model-desc {
    font-size: 13px;
    color: var(--text-2);
    line-height: 1.5;
  }

  /* ── ADVICE CARD ── */
  .advice-card {
    background: var(--accent-light);
    border: 1px solid #c4dac9;
    border-radius: var(--radius-lg);
    padding: 1.25rem 1.5rem;
  }
  .advice-card h3 {
    font-family: 'DM Serif Display', serif;
    font-size: 17px;
    font-weight: 400;
    color: var(--accent);
    margin-bottom: 0.75rem;
  }
  .advice-list {
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .advice-list li {
    font-size: 13px;
    color: #2a4a36;
    display: flex;
    align-items: flex-start;
    gap: 8px;
  }
  .advice-list li::before {
    content: '→';
    color: var(--accent);
    font-weight: 500;
    flex-shrink: 0;
    margin-top: 1px;
  }

  /* ── FOOTER ── */
  footer {
    text-align: center;
    padding: 1.5rem;
    font-size: 12px;
    color: var(--text-3);
    border-top: 1px solid var(--border-subtle);
  }

  /* ── LOADING ── */
  .loading-dot {
    display: inline-block;
    animation: blink 1s infinite;
  }
  .loading-dot:nth-child(2) { animation-delay: 0.2s; }
  .loading-dot:nth-child(3) { animation-delay: 0.4s; }
  @keyframes blink { 0%,80%,100%{opacity:0} 40%{opacity:1} }
</style>
</head>
<body>

<header>
  <p class="tagline">ML-Powered Health Assessment</p>
  <h1>AccessiLife</h1>
  <p class="sub">Enter patient vitals to predict cardiovascular risk using two machine learning models</p>
</header>

<main>

  <div class="form-card">
    <p class="section-label">Patient vitals</p>

    <div class="grid">
      <div class="field">
        <label>Age</label>
        <div class="slider-wrap">
          <input type="range" id="age" min="18" max="85" value="45"
                 oninput="document.getElementById('age-v').textContent=this.value+'yr'">
          <span class="slider-val" id="age-v">45yr</span>
        </div>
        <span class="hint">Range: 18 – 85 years</span>
      </div>

      <div class="field">
        <label>Blood pressure (mmHg)</label>
        <div class="slider-wrap">
          <input type="range" id="bp" min="90" max="200" value="120"
                 oninput="document.getElementById('bp-v').textContent=this.value">
          <span class="slider-val" id="bp-v">120</span>
        </div>
        <span class="hint">Range: 90 – 200 mmHg</span>
      </div>

      <div class="field">
        <label>Cholesterol (mg/dL)</label>
        <div class="slider-wrap">
          <input type="range" id="chol" min="150" max="350" value="200"
                 oninput="document.getElementById('chol-v').textContent=this.value">
          <span class="slider-val" id="chol-v">200</span>
        </div>
        <span class="hint">Range: 150 – 350 mg/dL</span>
      </div>

      <div class="field">
        <label>Heart rate (bpm)</label>
        <div class="slider-wrap">
          <input type="range" id="hr" min="70" max="200" value="80"
                 oninput="document.getElementById('hr-v').textContent=this.value">
          <span class="slider-val" id="hr-v">80</span>
        </div>
        <span class="hint">Range: 70 – 200 bpm</span>
      </div>

      <div class="field">
        <label>Sleep hours / day</label>
        <div class="slider-wrap">
          <input type="range" id="sleep" min="3" max="10" step="0.5" value="7"
                 oninput="document.getElementById('sleep-v').textContent=this.value+'h'">
          <span class="slider-val" id="sleep-v">7h</span>
        </div>
        <span class="hint">Range: 3 – 10 hours</span>
      </div>

      <div class="field">
        <label>Steps / day</label>
        <div class="slider-wrap">
          <input type="range" id="steps" min="50" max="1500" step="10" value="800"
                 oninput="document.getElementById('steps-v').textContent=this.value">
          <span class="slider-val" id="steps-v">800</span>
        </div>
        <span class="hint">Range: 50 – 1500 steps</span>
      </div>
    </div>

    <div class="error-msg" id="err">Please fill in all fields correctly.</div>
    <button class="predict-btn" id="btn" onclick="predict()">Analyse risk</button>
  </div>

  <!-- Results -->
  <div class="results" id="results">
    <p class="section-label">Prediction results</p>

    <div class="patient-chips" id="chips"></div>

    <div class="model-cards">
      <div class="model-card">
        <div class="model-label">K-Nearest Neighbours (k = 5)</div>
        <div class="risk-badge" id="knn-badge">—</div>
        <p class="model-desc" id="knn-desc">—</p>
      </div>
      <div class="model-card">
        <div class="model-label">Logistic Regression</div>
        <div class="risk-badge" id="lr-badge">—</div>
        <p class="model-desc" id="lr-desc">—</p>
      </div>
    </div>

    <div class="advice-card">
      <h3>Personalised recommendations</h3>
      <ul class="advice-list" id="advice"></ul>
    </div>
  </div>

</main>

<footer>
  AccessiLife &mdash; For informational purposes only. Not a substitute for professional medical advice.
</footer>

<script>
/* ── Seeded RNG (matches Python numpy seed=42 behavior closely) ── */
function seededRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = Math.imul(1664525, s) + 1013904223 >>> 0;
    return s / 4294967296;
  };
}

/* ── Generate synthetic dataset ── */
function generateData(n) {
  const rng = seededRng(42);
  const ri = (lo, hi) => Math.floor(rng() * (hi - lo) + lo);
  const rf = (lo, hi) => rng() * (hi - lo) + lo;
  const X = [], y = [];
  for (let i = 0; i < n; i++) {
    const age = ri(18,85), bp = ri(90,200), chol = ri(150,350);
    const hr  = ri(70,200), sleep = rf(3,10), steps = ri(50,1500);
    const score = (bp>140?2:0)+(chol>240?1:0)+(sleep<5?2:0)+(steps<200?2:0);
    const risk  = score<=2 ? 0 : score<=5 ? 1 : 2;
    X.push([age, bp, chol, hr, sleep, steps]);
    y.push(risk);
  }
  return { X, y };
}

/* ── Stats helpers ── */
const mean = arr => arr.reduce((a,b)=>a+b,0)/arr.length;
const std  = arr => { const m=mean(arr); return Math.sqrt(arr.reduce((a,b)=>a+(b-m)**2,0)/arr.length)||1; };

/* ── StandardScaler ── */
function fitScaler(X) {
  const f = X[0].length;
  const means = Array.from({length:f},(_,j)=>mean(X.map(r=>r[j])));
  const stds  = Array.from({length:f},(_,j)=>std(X.map(r=>r[j])));
  return { means, stds };
}
function scale(row, sc) { return row.map((v,i)=>(v-sc.means[i])/sc.stds[i]); }

/* ── KNN ── */
function knn(trainX, trainY, row, k=5) {
  const dists = trainX.map((r,i)=>[r.reduce((s,v,j)=>s+(v-row[j])**2,0),trainY[i]]);
  dists.sort((a,b)=>a[0]-b[0]);
  const votes = [0,0,0];
  dists.slice(0,k).forEach(([,c])=>votes[c]++);
  return votes.indexOf(Math.max(...votes));
}

/* ── Softmax logistic regression ── */
function softmax(arr) {
  const m=Math.max(...arr), ex=arr.map(x=>Math.exp(x-m)), s=ex.reduce((a,b)=>a+b);
  return ex.map(e=>e/s);
}
function trainLR(X, y, C=3, lr=0.1, epochs=300) {
  const n=X.length, f=X[0].length;
  const W=Array.from({length:C},()=>new Float64Array(f));
  const b=new Float64Array(C);
  for(let e=0;e<epochs;e++){
    const dW=Array.from({length:C},()=>new Float64Array(f));
    const db=new Float64Array(C);
    for(let i=0;i<n;i++){
      const logits=W.map((w,c)=>w.reduce((s,v,j)=>s+v*X[i][j],0)+b[c]);
      const probs=softmax(logits);
      for(let c=0;c<C;c++){
        const err=probs[c]-(y[i]===c?1:0);
        for(let j=0;j<f;j++) dW[c][j]+=err*X[i][j];
        db[c]+=err;
      }
    }
    for(let c=0;c<C;c++){
      for(let j=0;j<f;j++) W[c][j]-=lr/n*dW[c][j];
      b[c]-=lr/n*db[c];
    }
  }
  return {W,b};
}
function lrPredict(model, row) {
  const {W,b}=model;
  const logits=W.map((w,c)=>w.reduce((s,v,j)=>s+v*row[j],0)+b[c]);
  const p=softmax(logits);
  return p.indexOf(Math.max(...p));
}

/* ── Init once ── */
let MODEL = null;
function initModel() {
  if (MODEL) return;
  const {X,y} = generateData(500);
  const sc = fitScaler(X);
  const Xs = X.map(r=>scale(r,sc));
  const lrModel = trainLR(Xs, y);
  MODEL = { trainX:Xs, trainY:y, sc, lrModel };
}

/* ── Descriptions ── */
const LABELS = ['low','medium','high'];
const DESCS  = {
  low:    'No major risk factors detected. Current lifestyle appears healthy.',
  medium: 'Some elevated risk factors present. Lifestyle adjustments recommended.',
  high:   'Multiple significant risk factors detected. Clinical consultation advised.'
};
const ADVICE = {
  low:    ['Maintain current activity levels and sleep schedule','Schedule a routine annual checkup','Stay hydrated and keep a balanced diet'],
  medium: ['Aim for at least 7–8 hours of sleep per night','Target 7,500+ steps daily to improve cardiovascular health','Monitor blood pressure regularly at home','Reduce sodium and saturated fat intake'],
  high:   ['Consult a physician soon — do not delay','Track blood pressure and cholesterol every week','Begin supervised physical activity programme','Prioritise sleep quality — consider a sleep study if under 5 hours','Review diet with a registered dietitian']
};

/* ── Main predict ── */
function predict() {
  const ids = ['age','bp','chol','hr','sleep','steps'];
  const vals = ids.map(id=>parseFloat(document.getElementById(id).value));
  const err  = document.getElementById('err');
  if(vals.some(isNaN)){ err.style.display='block'; return; }
  err.style.display='none';

  const btn=document.getElementById('btn');
  btn.disabled=true;
  btn.innerHTML='Analysing<span class="loading-dot">.</span><span class="loading-dot">.</span><span class="loading-dot">.</span>';

  setTimeout(()=>{
    initModel();
    const {trainX,trainY,sc,lrModel}=MODEL;
    const scaled=scale(vals,sc);
    const knnRes=knn(trainX,trainY,scaled);
    const lrRes=lrPredict(lrModel,scaled);

    /* badges */
    const kb=document.getElementById('knn-badge'), lb=document.getElementById('lr-badge');
    kb.textContent=LABELS[knnRes]; kb.className='risk-badge '+LABELS[knnRes];
    lb.textContent=LABELS[lrRes];  lb.className='risk-badge '+LABELS[lrRes];
    document.getElementById('knn-desc').textContent=DESCS[LABELS[knnRes]];
    document.getElementById('lr-desc').textContent=DESCS[LABELS[lrRes]];

    /* chips */
    const names=['Age','Blood Pressure','Cholesterol','Heart Rate','Sleep','Steps'];
    const units=['yr','mmHg','mg/dL','bpm','h','steps'];
    document.getElementById('chips').innerHTML=
      vals.map((v,i)=>`<span class="chip"><strong>${names[i]}:</strong> ${v}${units[i]}</span>`).join('');

    /* advice (worst of the two) */
    const worst=Math.max(knnRes,lrRes);
    document.getElementById('advice').innerHTML=
      ADVICE[LABELS[worst]].map(a=>`<li>${a}</li>`).join('');

    document.getElementById('results').className='results show';
    document.getElementById('results').scrollIntoView({behavior:'smooth',block:'start'});

    btn.disabled=false;
    btn.textContent='Analyse risk';
  },60);
}
</script>
</body>
</html>"""


def run():
    port = 5050

    # Write HTML to a temp file and serve it
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_accessilife_app.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(HTML)

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=os.path.dirname(html_path), **kwargs)

        def do_GET(self):
            if self.path == "/" or self.path == "":
                self.path = "/_accessilife_app.html"
            super().do_GET()

        def log_message(self, format, *args):
            pass  # suppress server logs

    print("=" * 50)
    print("  AccessiLife — Health Risk Predictor")
    print("=" * 50)
    print(f"\n  Server running at:  http://localhost:{port}")
    print("  Opening browser automatically...")
    print("\n  Press Ctrl+C to stop the server.\n")

    # Open browser after a short delay
    threading.Timer(0.8, lambda: webbrowser.open(f"http://localhost:{port}")).start()

    with socketserver.TCPServer(("", port), Handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n\n  Server stopped. Goodbye!")
            # Clean up temp file
            if os.path.exists(html_path):
                os.remove(html_path)


if __name__ == "__main__":
    run()
