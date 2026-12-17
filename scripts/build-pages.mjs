// Titles, descriptions and link-preview cards live in seo.mjs.
// Writes the four app-style pages (app, simulations, benchmarks, privacy) so they share one header, footer and dialog.
// Run it with `node scripts/build-pages.mjs` after you change this file. The landing page is index.html, written by hand.
import { mkdirSync, writeFileSync } from "node:fs";
import { footerHtml } from "../src/site.js";
import { PAGES, metaTags, breadcrumb } from "./seo.mjs";

const ICON = `<link rel="icon" href="/brand/favicon.ico" sizes="48x48" /><link rel="icon" type="image/png" sizes="32x32" href="/brand/favicon-32.png" /><link rel="icon" type="image/png" sizes="16x16" href="/brand/favicon-16.png" />
  <link rel="apple-touch-icon" href="/brand/apple-touch-icon.png" /><link rel="manifest" href="/brand/site.webmanifest" /><meta name="theme-color" content="#F3F3F3" />`;
const head = (key, crumb, scheme = "light") => `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="color-scheme" content="${scheme}" />
  ${metaTags(key)}
  ${ICON}${scheme === "light dark" ? `\n  <meta name="theme-color" content="#121418" media="(prefers-color-scheme: dark)" />` : ""}
  ${breadcrumb(key, crumb)}
  <script src="/config.js"></script>
</head>`;

const nav = (cur) => `<nav class="nav-links" aria-label="Main">
        <a href="/app/"${cur === "app" ? ' aria-current="page"' : ""}>Predict</a>
        <a href="/simulations/"${cur === "sim" ? ' aria-current="page"' : ""}>Simulations</a>
        <a href="/benchmarks/"${cur === "bench" ? ' aria-current="page"' : ""}>Benchmarks</a>
        <a href="/models/"${cur === "models" ? ' aria-current="page"' : ""}>Models</a>
      </nav>`;
const brand = `<a class="brand" href="/" aria-label="OpenCell, home"><span class="mark" aria-hidden="true"></span><span><b>OpenCell</b></span></a>`;

const ABOUT = `<dialog id="about">
    <form method="dialog"><button class="x" aria-label="Close">×</button></form>
    <h2>About this page</h2>
    <p><b>OpenCell is an open source initiative by <a href="https://www.healthlabs.tech/" target="_blank" rel="noopener">Health Labs</a> to make medical research easier to see, test and share.</b> CellGemma is the first model we have added. More will follow.</p>
    <p><a href="https://huggingface.co/google/cellgemma-e4b" target="_blank" rel="noopener">CellGemma</a> is an open model from <b>Google DeepMind</b> (Apache 2.0). It reads a cell's baseline gene activity plus a treatment and predicts which genes switch on or off. OpenCell shows a prediction on a 3D cell, explains it in plain words and lets you download it. The predictions come from their model.</p>
    <h3>Please read</h3>
    <ul>
      <li><b>Predictions are not lab results.</b> They are the model's guess for a real control cell. Nobody has checked them in an experiment.</li>
      <li><b>Research only.</b> The model is not for diagnosis, patient care or medical decisions.</li>
      <li><b>Reported by Google.</b> The CellGemma report is a preprint and has not been peer reviewed. The published examples come from Google's report, model card and blog posts, and each one lists its sources.</li>
      <li><b>Download what you need.</b> We do not keep your results.</li>
    </ul>
    <h3>Credits</h3>
    <ul>
      <li><a href="/cellgemma/">CellGemma guide</a>: what the model is and how to run it</li>
      <li><a href="https://huggingface.co/google/cellgemma-e4b" target="_blank" rel="noopener">CellGemma model card</a>, <a href="https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/" target="_blank" rel="noopener">launch post</a> and <a href="https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf" target="_blank" rel="noopener">report</a>, by Google DeepMind.</li>
      <li>Protein locations: <a href="https://www.proteinatlas.org/" target="_blank" rel="noopener">Human Protein Atlas</a> and <a href="https://www.uniprot.org/" target="_blank" rel="noopener">UniProt</a> (CC BY 4.0). Gene positions: <a href="https://www.ensembl.org/" target="_blank" rel="noopener">Ensembl</a>. Gene descriptions: <a href="https://mygene.info/" target="_blank" rel="noopener">MyGene.info</a> and NCBI.</li>
    </ul>
    <p class="fine"><b>OpenCell is independent.</b> It is not affiliated with, sponsored by or endorsed by Google or Google DeepMind.</p>
  </dialog>`;

function explorer({ page, key, crumb, h1, status, side = "", cls = "" }) {
  return `${head(key, crumb, page === "app" ? "light dark" : "light")}
<body data-page="${page}">
  <noscript><p>${PAGES[key].description} Read the <a href="/cellgemma/">CellGemma guide</a>, or see <a href="/">what OpenCell is</a>. This page needs JavaScript.</p></noscript>
  <div class="app${cls}"${cls ? ' data-mode="result"' : ""}>
    <header class="top">
      <div class="nav-l">${brand}${nav(page)}</div>
      <div class="top-r">
        ${status ? `<span class="note-pill" id="status" data-tone="wait" title="Checking the model server"><i></i><span>Checking the model…</span></span>` : ""}
        <span class="usage" id="usage" data-testid="usage" hidden><i></i><span></span></span>
        <button class="ghost" id="signout" hidden>Sign out</button>
        <button class="ghost" id="aboutBtn" type="button" aria-label="About OpenCell" title="About OpenCell"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="7.4" r="1.3"/><path d="M12 10.9v6.1" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg></button>
      </div>
    </header>

    <nav class="rail" id="rail" aria-label="Examples"></nav>

    <main class="stage" id="stage">
      <div class="view" id="view">
        <canvas id="gl" aria-label="3D cell. Drag to turn it. Click a part to learn about it."></canvas>
        <div class="cellskel" aria-hidden="true"><i class="sk round"></i><i class="sk round core"></i></div><span class="sr-only" role="status" id="cellloading">Loading the 3D cell…</span>
        <canvas id="field" hidden></canvas>
        <div class="chart" id="chart" hidden></div>
        <div class="pins" id="pins"></div>
        <div class="titleblock">${h1 ? `<h1 id="title">${h1}</h1>` : `<p id="title"></p>`}<p id="sub"></p><span class="badge" id="badge"></span></div>
        <div class="modes" id="modes" role="group" aria-label="View"></div>
        <div class="legend" id="legend" aria-label="Parts of the cell. Pick one to open it."></div>
        <button class="back" id="back" hidden>← Back to the cell</button>
        <div class="tip" id="tip">Drag to turn · Click a part to open it</div>
        <p class="fieldcap" id="fieldcap" hidden></p>
      </div>
      <div class="scrub" id="scrub">
        <button class="play" id="play" aria-label="Play or pause the tour"></button>
        <div class="track"><input id="range" type="range" min="0" max="1000" value="0" aria-label="Step through the example" /><div class="ticks" id="ticks"></div></div>
        <span class="auto" id="auto">Auto tour</span>
      </div>
    </main>

    <aside class="side" id="side">${side}</aside>
    ${footerHtml()}
  </div>
  ${page === "app" ? `<div class="gate" id="gate"><div class="gate-card" role="status"><div class="gate-brand"><span class="mark" aria-hidden="true"></span><b>OpenCell</b></div><p class="muted">Getting ready…</p></div></div>` : ""}
  ${ABOUT}
  <script type="module" src="/src/main.js"></script>
</body>
</html>
`;
}

const LANDING_FOOT = `<footer class="foot" data-testid="footer"><div class="wrap">
    <div><a class="brand" href="/"><img src="/brand/opencell-mark.webp" width="38" height="38" alt="" /><span>OpenCell</span></a>
      <p>An open-source initiative by <a href="https://www.healthlabs.tech/" target="_blank" rel="noopener">Health Labs</a> to make medical research easier to see, test and share. CellGemma is a model by Google DeepMind. OpenCell is independent and not affiliated with Google.</p></div>
    <div><h3>Product</h3><ul><li><a href="/app/">Try it now</a></li><li><a href="/simulations/">Simulations</a></li><li><a href="/benchmarks/">Reported benchmarks</a></li><li><a href="/models/">Models</a></li></ul></div>
    <div><h3>Project</h3><ul><li><a data-repo href="https://github.com/healthlabstech/opencell" target="_blank" rel="noopener">GitHub</a></li><li><a href="/privacy/">Privacy</a></li><li><a href="/#credits">Credits</a></li><li><a href="mailto:security@healthlabs.tech">Security</a></li></ul></div>
    <div><h3>CellGemma</h3><ul><li><a href="/cellgemma/">CellGemma guide</a></li><li><a href="https://huggingface.co/google/cellgemma-e4b" target="_blank" rel="noopener">Model card</a></li><li><a href="https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/" target="_blank" rel="noopener">Launch post</a></li><li><a href="https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf" target="_blank" rel="noopener">Report</a></li></ul></div>
    <div class="legal"><span>© Health Labs · Open source, Apache-2.0</span><span>Research use only. Not for diagnosis or patient care.</span></div>
  </div></footer>`;

const privacy = `${head("privacy", "Privacy")}
<body data-page="privacy">
  <a class="skip" href="#main">Skip to content</a>
  <header class="tb" id="tb"><a class="brand" href="/" aria-label="OpenCell, home"><img src="/brand/opencell-mark.webp" width="38" height="38" alt="" /><span>OpenCell</span></a>
    <nav aria-label="Main"><a href="/app/">Predict</a><a href="/simulations/">Simulations</a><a href="/benchmarks/">Benchmarks</a><a href="/models/">Models</a></nav>
    <div class="r"><a class="btn" data-repo href="https://github.com/healthlabstech/opencell" target="_blank" rel="noopener">GitHub</a><a class="btn primary" href="/app/">Try it now</a></div></header>
  <main class="doc" id="main"><div class="wrap narrow">
    <h1>What we keep, and what we do not</h1>
    <p class="updated">Plain-language summary. It describes how the hosted service is built to work.</p>

    <h2>The short version</h2>
    <ul>
      <li>We do not store your results. Download what you need before you close the tab.</li>
      <li>We use your Google account only to check that you are a real person and to count your free runs.</li>
      <li>We keep a scrambled id and a number. We never keep your name, your email or your picture.</li>
      <li>The inputs and answers of each run are logged on our servers <b>with no link to you</b>, so we can learn how the model is used.</li>
    </ul>

    <h2>Signing in with Google</h2>
    <p>When you sign in, Google gives your browser a signed proof of who you are. Our gateway checks that proof, takes out one value (Google's permanent id for your account), scrambles it with a secret key that only the server knows, and throws the rest away. The scrambled id cannot be turned back into your account. Your name and email are never written down.</p>
    <p>The sign-in script is loaded from Google, so Google sees that you opened this page and may set its own cookies. Everything else on the site, including fonts, is served by us.</p>

    <h2>What the hosted service keeps</h2>
    <table>
      <tr><th>What</th><th>Why</th><th>How</th></tr>
      <tr><td>A scrambled account id and how many free runs it has used</td><td>To give each person a fair number of free runs</td><td>One-way scrambled. No name, no email.</td></tr>
      <tr><td>A scrambled device id and a run count</td><td>A second limit per device, so one person cannot sign in with many accounts</td><td>A random id your browser makes, scrambled again on our side. It can be cleared, so this limit is soft.</td></tr>
      <tr><td>A scrambled network address and a daily count</td><td>A backstop against abuse</td><td>Scrambled, with the date. Old rows are deleted.</td></tr>
      <tr><td>An anonymous run log</td><td>To learn how the model is used and where it helps</td><td>The date (not the time), the dataset, the cell number, the treatment, the settings, the model's answer and how long it took. No account id, device, address or token is in it. Failed runs are not logged.</td></tr>
    </table>
    <p>Your results are held in memory for up to 15 minutes so your browser can pick them up, then dropped. They are not saved to your account, and we cannot show them to you again later.</p>

    <h2>About the anonymous log</h2>
    <p>Because the log has no link to you, we cannot find or delete one person's entries on request. Do not type anything personal into a treatment field. We may use the log to study how CellGemma is used and may share findings in aggregate.</p>

    <h2>Public databases</h2>
    <p>Gene descriptions come from NCBI (through MyGene). Our server looks these up by gene name and keeps a short-lived copy.</p>

    <h2>If you use your own server or self-host</h2>
    <p>Then your runs go only to the server you connect. They do not pass through ours, and nothing is logged by us. The Simulations and Benchmarks pages are fixed examples and send nothing.</p>

    <h2>Research use only</h2>
    <p>CellGemma predicts what a cell might do. It is for research. It is not for diagnosis, patient care or medical decisions, and predictions have not been checked in a lab.</p>
    <p class="updated">Questions: open an issue on <a href="https://github.com/healthlabstech/opencell" target="_blank" rel="noopener">GitHub</a>, or write to <a href="mailto:security@healthlabs.tech">security@healthlabs.tech</a> for anything about security.</p>
  </div></main>
  ${LANDING_FOOT}
  <script src="/src/landing.js" type="module"></script>
</body>
</html>
`;


const MODELS_SIDE = `<div class="pane pane-l"><div class="card modelist"><h1>Models</h1><p class="body">OpenCell is an initiative to make medical research better. CellGemma is the first of many models. Any model with an API can plug in.</p>
      <a class="mrow on" href="/models/" aria-current="page"><span class="mi">C</span><span><b>CellGemma</b><small>Cells · by Google DeepMind</small></span></a>
      <a class="mrow" href="/app/" data-connect><span class="mi">+</span><span><b>Your model</b><small>Paste a URL and a key</small></span></a>
      <span class="mrow soon"><span class="mi">+</span><span><b>Another project</b><small>Proteins, tissues and more</small></span></span></div></div>
    <div class="pane pane-r"><div class="card takes"><h2>What CellGemma takes in</h2>
      <div class="io"><i class="dot blue"></i><b>Assay</b><p>One of 13 trained datasets, such as <span class="nb">Tahoe-100M</span> or K562 knockdown</p></div>
      <div class="io"><i class="dot blue"></i><b>Control cell</b><p>A real baseline cell: its top 1,000 active genes</p></div>
      <div class="io"><i class="dot blue"></i><b>Treatment</b><p>A drug (name, structure, dose), a gene knockdown, a cytokine or a clinical treatment</p></div>
      <h2 class="back-h">What comes back</h2>
      <div class="io"><i class="dot red"></i><b>Ranked genes</b><p>Up (+) and down (−), most changed first</p></div>
      <div class="io"><i class="dot teal"></i><b>Change per gene</b><p>Predicted change in RNA level (natural log) from a trained decoder</p></div>
      <p class="credit-line">CellGemma is a model by Google DeepMind (Apache 2.0). <a href="https://huggingface.co/google/cellgemma-e4b" target="_blank" rel="noopener">Model card</a> · <a href="https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/" target="_blank" rel="noopener">Launch post</a> · <a href="https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf" target="_blank" rel="noopener">Report</a>. OpenCell is independent and not affiliated with Google.</p>
      <div class="conn-card" id="modelConn"><b>Not connected <i class="dot off"></i></b><p>Connect a CellGemma server to run predictions.</p><a class="link" href="/app/">Connect</a></div></div></div>`;

const out = (dir, html) => { mkdirSync(dir, { recursive: true }); writeFileSync(`${dir}/index.html`, html); console.log("wrote", dir + "/index.html"); };
out("app", explorer({ page: "app", key: "app", crumb: "Predict", h1: "Run CellGemma on a real cell", status: true }));
out("simulations", explorer({ page: "sim", key: "simulations", crumb: "Simulations", h1: "CellGemma examples", status: false }));
out("benchmarks", explorer({ page: "bench", key: "benchmarks", crumb: "Reported benchmarks", h1: "CellGemma benchmarks", status: false }));
out("models", explorer({ page: "models", key: "models", crumb: "Models", status: false, side: MODELS_SIDE, cls: " live-3" }));
out("privacy", privacy);
