"use strict";
const $ = id => document.getElementById(id);
const personal = document.body.dataset.mode === "personal";
const params = () => Object.fromEntries((personal?["symbol","days"]:["symbol","other","days","model","horizon"]).map(k => [k,$(k).value]));
const num = (n,d=2) => n == null ? "—" : n.toLocaleString("en-IN",{minimumFractionDigits:d,maximumFractionDigits:d});
const money = n => n == null ? "—" : "₹"+num(n);
const percent = n => n == null ? "—" : num(n)+"%";
const signed = n => (n>0?"+":"")+percent(n);
const tone = n => n>=0 ? "up":"down";
const date = s => new Date(s).toLocaleDateString("en-GB",{day:"numeric",month:"short",year:"numeric",timeZone:"UTC"});
const utc = s => new Date(s).toISOString().slice(0,19).replace("T"," ")+" UTC";
const escape = value => String(value).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const titles = {overview:"Market overview",analytics:"Stock analytics",forecast:"Forecast explorer",
  performance:"Forecast performance",compare:"Stock comparison",research:"Research copilot",methodology:"Methodology"};
const colors = ["#00796e","#365cca","#b46816","#8a60b3"];
let data, controller, view, chartMode="Candles", overlay="None", chartObserver;
const choices = [...$("symbol").options];
const other = document.createElement("select");
other.id="other";
other.setAttribute("aria-label","Comparison stock");
other.replaceChildren(...choices.map(o => o.cloneNode(true)));
other.value="TCS";
other.hidden=true;
$("controls").append(other);

function search(){
  const query=$("search").value.trim().toLowerCase();
  const found=choices.filter(o=>o.value.toLowerCase().includes(query)||o.dataset.name.toLowerCase().includes(query));
  $("suggestions").hidden=!query;
  $("suggestions").replaceChildren(...found.map(o=>{
    const item=document.createElement("button");
    item.textContent=o.value+" · "+o.dataset.name;
    item.onclick=()=>{
      $("symbol").value=o.value;
      $("search").value="";
      $("suggestions").hidden=true;
      load();
    };
    return item;
  }));
  if(!found.length) $("suggestions").textContent="No supported stock found";
}
$("search").addEventListener("input",search);
$("search").addEventListener("keydown",e=>{
  if(e.key==="Enter") $("suggestions").querySelector("button")?.click();
  if(e.key==="Escape") $("suggestions").hidden=true;
});
document.addEventListener("click",e=>{
  if(!e.target.closest(".search,#suggestions")) $("suggestions").hidden=true;
});
for(const select of document.querySelectorAll("select")) select.onchange=load;

async function load(){
  if(other.value===$("symbol").value) other.value=choices.find(o=>o.value!==$("symbol").value).value;
  controller?.abort();
  controller=new AbortController();
  const {signal}=controller;
  $("status").textContent="Loading market data…";
  $("content").replaceChildren();
  data=null;
  $("caption").textContent="";
  $("title").textContent="";
  $("fresh").textContent="";
  $("content").setAttribute("aria-busy","true");
  try{
    const res=await fetch("/api/dashboard?"+new URLSearchParams(params()),{signal});
    const result=await res.json();
    if(!res.ok) throw Error(result.error);
    data=result;
    $("status").textContent="";
    $("controls").hidden=false;
    render();
  }catch(err){
    if(signal.aborted) return;
    $("content").replaceChildren();
    $("status").textContent=personal?"No verified history available. Run python jobs.py refresh and retry. ":"Market data unavailable. ";
    const retry=document.createElement("button");
    retry.textContent="Retry";
    retry.onclick=load;
    $("status").append(retry);
  }finally{
    if(!signal.aborted) $("content").removeAttribute("aria-busy");
  }
}

function summary(s){
  const r=s.risk, last=s.latest;
  const daily=last.Price_Change*100;
  return `<div class="metrics">
    <div><small>Last close</small><strong>${money(last.Close)}</strong><small class="${tone(daily)}">${signed(daily)} last session</small></div>
    <div><small>Period return</small><strong class="${tone(r.change)}">${signed(r.change)}</strong><small>${data.days} sessions</small></div>
    <div><small>Annualized volatility</small><strong>${percent(r.volatility)}</strong><small>Daily log returns</small></div>
    <div><small>Max drawdown</small><strong class="down">${percent(r.drawdown)}</strong><small>Peak to trough</small></div></div>`;
}

function panel(title,body,extra=""){
  return `<article class="panel"><div class="bar"><h2>${title}</h2>${extra}</div>${body}</article>`;
}
function table(headers,rows){
  return `<div class="scroll"><table><thead><tr>${headers.map(h=>"<th>"+h+"</th>").join("")}</tr></thead>
    <tbody>${rows.join("")}</tbody></table></div>`;
}
function row(items,selected=false){
  return `<tr class="${selected?"selected":""}">${items.map(v=>"<td>"+v+"</td>").join("")}</tr>`;
}
function chart(title,tabs=""){
  return panel(title,'<div class="chart"><canvas tabindex="0" aria-label="'+title+' chart. Use arrow keys for values."></canvas><div class="tip" hidden></div></div><div class="legend"></div>',tabs);
}
function buttons(values,active,key){
  return '<div class="tabs">'+values.map(v=>`<button data-${key}="${v}" class="${v===active?"active":""}">${v}</button>`).join("")+'</div>';
}

function originalForecast(){
  const m=data.model, f=m.forecast;
  const point=f?`<div class="big">${money(f.point)}</div><p>Next session · ${date(f.target)}</p>`:
    `<p class="notice">Forecast withheld. ${escape(m.reason)}</p>`;
  const details=m.history.length?`<p class="line">Recent replay MAE <b>${money(m.mae)}</b></p>
    <p class="muted">Seven historical estimates. Training dates are unverified.</p>
    ${m.outside.length?'<p class="line muted">Inputs outside scaler range · '+m.outside.join(", ")+'</p>':""}`:"";
  return panel("Original Bi-LSTM",point+details+
    (view==="overview"?'<a class="action" href="#forecast">View historical estimates →</a>':""));
}
function forecast(){
  const m=data.model, f=m.projection;
  if(!f || data.stock.stale) return panel("Delayed forecast","<p>The latest eligible session is unavailable. The previous estimates remain in Performance.</p>");
  const estimated=(f.point/f.origin-1)*100;
  const interval=f.low==null?"Insufficient calibration data":`<small>Estimated 90% interval</small>
    <div class="track"><i></i></div>
    <div class="spread value"><span>${money(f.low)}</span><span>${money(f.high)}</span></div>`;
  return panel("Delayed forecast",`<small>${m.name} · ${data.horizon} session${data.horizon===1?"":"s"} ahead</small>
    <div class="big">${money(f.point)}</div><span class="${tone(estimated)} value">${signed(estimated)}</span> <small>vs. ${date(f.cutoff)} close</small>
    <div class="range">${interval}</div>
    <div class="spread"><span class="muted">Target session</span><b>${date(f.target)}</b></div>
    <div class="line spread"><span class="muted">Input close</span><b>${money(f.origin)}</b></div>
    <div class="line spread"><span class="muted">Test MAE</span><b>${money(m.metrics.mae)}</b></div>
    <div class="line spread"><span class="muted">Interval coverage</span><b>${percent(m.metrics.coverage)}</b></div>
    ${view==="overview"?'<a href="#forecast" class="action">Inspect forecast →</a>':
      `<p class="line muted">Cutoff ${f.cutoff} · Version ${m.version}<br>Generated ${utc(m.generated)}<br>${m.calibration} calibration observations</p>`}`);
}

function comparison(){
  const rows=data.models.map(m=>{
    const v=m.metrics;
    return row([`<button data-model="${m.name}">${m.name}</button>`,v?.n??0,money(v?.mae),money(v?.rmse),percent(v?.mape),
      percent(v?.direction),percent(v?.coverage),v?.skill==null?"—":`<span class="${tone(v.skill)}">${signed(v.skill)}</span>`],m.name===data.model.name);
  });
  const m=data.model.metrics;
  return panel("Model comparison",table(["Model","Samples","MAE","RMSE","MAPE","Direction","Coverage","MAE improvement"],rows)
    +`<p class="muted line">${date(m.start)+" – "+date(m.end)+" · Held-out backtest. Improvement measures MAE reduction against persistence."}</p>`,
    view==="performance"?"":'<a href="#performance">View performance →</a>');
}

function analytics(){
  const {latest:l,rows}=data.stock;
  const signals=[["RSI (14)",l.RSI],["MACD",l.MACD],["Signal (9)",l.MACD_SIGNAL],["SMA (50)",l.SMA_50],["Upper band",l.BB_UPPER],["Lower band",l.BB_LOWER],["ATR (14)",l.ATR]];
  return summary(data.stock)+`<div class="grid">${chart("Price and volume",buttons(["Candles","Line"],chartMode,"mode")+buttons(["None","SMA","Bands"],overlay,"overlay"))}
    ${panel("Technical indicators",signals.map(([name,value])=>`<div class="spread line"><span>${name}</span><b>${num(value)}</b></div>`).join(""))}</div>`
    +panel("Historical OHLCV",table(["Session","Open","High","Low","Close","Volume"],rows.slice().reverse().map(r=>row([date(r.session),money(r.Open),money(r.High),money(r.Low),money(r.Close),num(r.Volume,0)]))));
}

function explanation(){
  const m=data.model;
  if(!m.projection) return panel("Model explanation","No current projection.");
  if(!m.explanation.length) return panel("Model explanation",m.name==="Persistence"?"The last observed close is carried forward.":"Feature attribution is unavailable for this neural network.");
  return panel("Feature contributions",`<p class="muted">Intercept ${signed(m.base)}. Contributions add to the predicted return in percentage points. Inputs use the transformed features before standardization. These values describe model behavior.</p>`+
    table(["Input","Value","Contribution (pp)"],m.explanation.map(e=>row([e.name,num(e.value,4),`<span class="${tone(e.impact)}">${e.impact>0?"+":""}${num(e.impact,4)}</span>`]))));
}

function outcomes(){
  const m=data.model;
  const rows=m.history.slice().reverse().map(r=>row([date(r.cutoff),date(r.target),money(r.origin),money(r.point),money(r.actual),money(Math.abs(r.actual-r.point)),
    r.low==null?"—":r.actual>=r.low && r.actual<=r.high?"Inside":"Outside"]));
  return panel("Prediction history",table(["Data through","Target","Prior close","Prediction","Actual close","Absolute error","90% interval"],rows),
    '<small>'+m.name+' · '+rows.length+' observations</small>');
}

function peerView(){
  const peer=other.cloneNode(true);
  peer.id="peer";
  peer.hidden=false;
  peer.querySelectorAll("option").forEach(o=>o.disabled=o.value===data.stock.symbol);
  const stocks=[data.stock,data.other];
  return chart("Price index · first close = 100",'<label>Compare with '+peer.outerHTML+'</label>')+
    panel("Shared dates · "+date(data.common[0])+" – "+date(data.common.at(-1)),table(["Stock","Close","Return","Volatility","Drawdown"],stocks.map(s=>row([
      s.name,money(s.comparison.close),signed(s.comparison.change),percent(s.comparison.volatility),percent(s.comparison.drawdown)]))));
}
function research(){
  return panel("Ask about "+data.stock.symbol,`<p class="muted">Price estimates come from the selected model. Indicator commentary is labeled by source. Compare with <select id="peer" aria-label="Comparison stock">${other.innerHTML}</select></p>
    <form id="question"><textarea aria-label="Research question" required maxlength="400" placeholder="How reliable has this model been?"></textarea>
    <div class="tabs">${["Explain the forecast","Compare volatility","Which model performed better?","Explain RSI and MACD"].map(q=>`<button type="button" data-question="${q}">${q}</button>`).join("")}</div>
    <button class="primary action" type="submit">Ask copilot</button></form>
    <div class="answer" role="status"></div>`);
}
async function ask(event){
  event.preventDefault();
  const button=event.target.querySelector(".primary");
  const output=document.querySelector(".answer");
  button.disabled=true;
  output.textContent="Checking the selected evidence…";
  try{
    const result=await fetch("/api/research",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({...params(),question:event.target.querySelector("textarea").value})});
    const answer=await result.json();
    if(!result.ok) throw Error(answer.error);
    output.innerHTML=`<h2 class="line">${escape(answer.label)}</h2>${answer.sections.map(s=>"<p>"+escape(s)+"</p>").join("")}
      <small>${answer.evidence.map(s=>escape(s.symbol+" · "+s.source+" · "+s.session+" · refreshed "+utc(s.refreshed))).join("<br>")}<br>
      Model ${answer.version} · generated ${utc(answer.generated)}</small>`;
  }catch(e){output.textContent=e.message}finally{button.disabled=false}
}
function methodology(){
  const m=data.model;
  return panel("Data and limitations",`<div class="prose">
    <p>${escape(data.stock.source)} · ${escape(data.stock.basis)}. <a href="https://www.kaggle.com/datasets/dilipreddy12/stockiq-ohlc-daily/versions/3" target="_blank" rel="noopener">Initial sample ↗</a> · <a href="https://www.kaggle.com/datasets/adityadeshmukh05/nifty500-daily-ohlcv" target="_blank" rel="noopener">Daily updates ↗</a></p>
    <p>Public prices are delayed by at least 30 calendar days. The forecast starts at the last released close, so its target may already have passed in calendar time. Historical errors appear in Performance. The archive omits the special session on 8 November. Incomplete or missing sessions are skipped. Horizons count recorded sessions. Corporate action adjustments may differ across providers.</p>
    <h2>Forecasting</h2><p>Persistence repeats the last close. Ridge and boosted trees use the latest 15 transformed features. The Bi-LSTM reads a 60-session window in both directions. Each horizon predicts a direct return from the last observed close. Training ended ${m.metadata.cutoff}.</p>
    <h2>Evaluation</h2><p>Residuals through ${m.metadata.validation_end} set the 5th and 95th percentile bounds. The later holdout uses rolling origins with frozen weights. Coverage measures the fraction of outcomes inside the bounds. Changing market conditions can reduce coverage.</p>
    <p>MAE averages absolute errors. RMSE emphasizes larger errors. MAPE averages absolute percentage errors. Direction compares the signs of predicted and actual changes, including ties. Positive improvement indicates lower MAE than persistence.</p>
    <h2>Accountability</h2><p>Each prediction uses inputs ending before its target date. Horizons count available observations. The estimated target uses the exchange calendar and may shift if observations are missing. The performance table compares these retrospective estimates with observed closes. No live trading calls are issued.</p>
    <h2>Research copilot</h2><p>An optional AI model interprets technical signals. The local alternative uses momentum and trend rules. Neither sets the numerical forecast. The application computes and renders all figures. The local model ranks reference questions by TF-IDF cosine similarity and selects matching evidence.</p></div>`);
}

function drawChart(){
  const canvas=document.querySelector("canvas"), tip=document.querySelector(".tip");
  const ctx=canvas.getContext("2d");
  const prices=["overview","analytics"].includes(view);
  const candles=prices && chartMode==="Candles";
  const history=prices?data.stock.rows:view==="compare"?data.common.map(session=>({session})):data.model.history;
  const dates=history.map(r=>r.session||r.target);
  const lines=[];
  const series=(name,values,color=colors[lines.length])=>lines.push({name,values,color});
  if(prices){
    if(!candles) series("Close",history.map(r=>r.Close));
    if(view==="analytics" && overlay==="SMA") series("SMA (50)",history.map(r=>r.SMA_50),colors[1]);
    if(view==="analytics" && overlay==="Bands"){
      series("Upper band",history.map(r=>r.BB_UPPER),colors[2]);
      series("Lower band",history.map(r=>r.BB_LOWER),colors[3]);
    }
  }else if(view==="compare"){
    for(const stock of [data.stock,data.other]){
      const byDate=new Map(stock.rows.map(r=>[r.session,r.Close]));
      const start=byDate.get(dates[0]);
      series(stock.symbol,dates.map(d=>100*byDate.get(d)/start));
    }
  }else{
    series("Actual",history.map(r=>r.actual));
    series("Predicted",history.map(r=>r.point));
  }
  const values=lines.flatMap(l=>l.values);
  if(candles) values.push(...history.flatMap(r=>[r.Low,r.High]));
  const showBand=view==="forecast" && !personal && history.every(r=>r.low!=null);
  if(showBand) values.push(...history.flatMap(r=>[r.low,r.high]));
  const top=Math.max(...values), bottom=Math.min(...values);
  const pad=(top-bottom||1)*.06, max=top+pad, min=bottom-pad;
  const legend=document.querySelector(".legend");
  if(showBand) legend.textContent="Shaded area · estimated 90% interval";
  for(const item of [...(candles?[{name:"Up",color:"#008878"},{name:"Down",color:"#cf5963"}]:[]),
                     ...lines,...(prices?[{name:"Volume",color:"#9cb4c5"}]:[])]){
    const label=document.createElement("span"), dot=document.createElement("i");
    dot.style.background=item.color;
    label.append(dot,item.name);
    legend.append(label);
  }
  let index=-1;
  function paint(){
    const width=canvas.clientWidth,height=canvas.clientHeight,scale=window.devicePixelRatio||1;
    canvas.width=width*scale;
    canvas.height=height*scale;
    ctx.scale(scale,scale);
    const right=width-66, baseline=height-(prices?76:30);
    const step=(right-6)/history.length;
    const x=i=>6+(i+.5)*step;
    const y=v=>10+(baseline-10)*(max-v)/(max-min);
    ctx.font="11px Segoe UI, sans-serif";
    ctx.fillStyle="#5b6c7e";
    for(let k=0;k<=5;k++){
      const value=min+(max-min)*k/5;
      ctx.fillStyle="#e2e9ee";
      ctx.fillRect(0,y(value),right,1);
      ctx.fillStyle="#5b6c7e";
      ctx.fillText(num(value,1),right+7,y(value)+4);
    }
    const ticks=width<450?3:5;
    for(let k=0;k<ticks;k++){
      const i=Math.round(k*(history.length-1)/(ticks-1));
      const label=date(dates[i]).split(" ").slice(0,2).join(" ");
      ctx.fillText(label,Math.max(0,x(i)-18),height-6);
    }
    const maxVol=prices?Math.max(...history.map(r=>r.Volume)):0;
    if(prices) history.forEach((r,i)=>{
      const rise=r.Close>=r.Open;
      const w=Math.max(1,step*.7);
      ctx.fillStyle=rise?"#9fd4cd":"#e8b3bb";
      const h=36*r.Volume/(maxVol||1);
      ctx.fillRect(x(i)-w/2,height-25-h,w,h);
      if(candles){
        ctx.fillStyle=rise?"#008878":"#cf5963";
        ctx.fillRect(x(i)-.5,y(r.High),1,y(r.Low)-y(r.High));
        ctx.fillRect(x(i)-w/2,y(Math.max(r.Close,r.Open)),w,Math.max(1,Math.abs(y(r.Close)-y(r.Open))));
      }
    });
    if(showBand){
      ctx.beginPath();
      history.forEach((row,i)=>ctx.lineTo(x(i),y(row.high)));
      for(let i=history.length-1;i>=0;i--) ctx.lineTo(x(i),y(history[i].low));
      ctx.closePath();
      ctx.fillStyle="rgba(54,92,202,.12)";
      ctx.fill();
    }
    for(const line of lines){
      ctx.beginPath();
      line.values.forEach((v,i)=>i?ctx.lineTo(x(i),y(v)):ctx.moveTo(x(i),y(v)));
      if(prices && line.name==="Close"){
        const shade=ctx.createLinearGradient(0,0,0,baseline);
        shade.addColorStop(0,"rgba(0,130,112,.22)");
        shade.addColorStop(1,"rgba(0,130,112,.01)");
        ctx.save();
        const area=new Path2D();
        area.moveTo(x(0),baseline);
        line.values.forEach((v,i)=>area.lineTo(x(i),y(v)));
        area.lineTo(x(history.length-1),baseline);
        ctx.fillStyle=shade;
        ctx.fill(area);
        ctx.restore();
      }
      ctx.lineWidth=1.8;
      ctx.strokeStyle=line.color;
      ctx.stroke();
    }
    tip.hidden=index<0;
    if(index<0) return;
    ctx.fillStyle="#708698";
    ctx.fillRect(x(index),0,1,height-20);
    const r=history[index];
    tip.textContent=date(dates[index])+"\n"+(prices?
      "Open "+money(r.Open)+"\nHigh "+money(r.High)+"\nLow "+money(r.Low)+"\nClose "+money(r.Close)+"\nVolume "+num(r.Volume,0):
      lines.map(l=>l.name+" "+(view==="compare"?num(l.values[index]):money(l.values[index]))).join("\n"));
    tip.style.left=Math.max(0,x(index)>width/2?x(index)-tip.offsetWidth-10:x(index)+10)+"px";
    canvas.setAttribute("aria-label",tip.textContent);
  }
  canvas.onpointermove=e=>{
    index=Math.min(history.length-1,Math.max(0,Math.floor((e.offsetX-6)*history.length/(canvas.clientWidth-72))));
    paint();
  };
  canvas.onpointerleave=()=>{index=-1;paint()};
  canvas.onkeydown=e=>{
    if(!["ArrowLeft","ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    index=Math.min(history.length-1,Math.max(0,index+(e.key==="ArrowRight"?1:-1)));
    paint();
  };
  chartObserver=new ResizeObserver(paint);
  chartObserver.observe(canvas);
}

function render(){
  if(!data) return;
  chartObserver?.disconnect();
  view=location.hash.slice(1);
  if(!Object.hasOwn(titles,view)) view="overview";
  document.querySelectorAll("nav a").forEach(a=>{
    if(a.hash==="#"+view) a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  });
  const s=data.stock;
  if(personal && !["overview","analytics","forecast","methodology"].includes(view)) view="overview";
  $("source").textContent=personal?s.source:"NSE · 30-day delay";
  $("fresh").textContent=personal?(s.stale?"Stale · ":"")+"Refreshed "+utc(s.refresh):(s.stale?"Behind · ":"")+"Data through "+date(s.latest.session);
  $("fresh").classList.toggle("stale",s.stale);
  $("section").textContent=titles[view];
  $("title").textContent=s.name;
  $("caption").textContent=s.symbol+".NS · "+date(s.latest.session)+(personal?" · daily bar (IST) · "+s.basis:" · Daily close in INR · Eligible through "+date(s.eligible));
  if(personal){
    const warning=s.missing.length?`<p class="notice">Missing NSE sessions · ${s.missing.join(", ")}. Only completed daily bars are shown.</p>`:"";
    const prices=chart("Price and volume",buttons(["Candles","Line"],chartMode,"mode"));
    const m=data.model;
    const pages={
      overview:()=>summary(s)+`<div class="grid">${prices}${originalForecast()}</div>`,
      analytics,
      forecast:()=>m.history.length?`<div class="grid">${chart("Actual vs. predicted · historical replay")}${originalForecast()}</div>`
        +panel("Observed sessions",table(["Input cutoff","Target","Actual","Estimate"],m.history.map(r=>row([r.cutoff,r.target,money(r.actual),money(r.point)])))):originalForecast(),
      methodology:()=>panel("Private NSE research",`<p>${escape(s.source)} · ${escape(s.basis)}. The last close is the latest complete session, with no live quote substitution.</p>
        <p class="line">The original model uses 60 observed sessions and 15 features. The seven-session replay compares estimates with the next observed close. Original training dates and preprocessing provenance are incomplete.</p>
        <p class="line">Provider market timestamp · ${escape(s.market_time)}. This timestamp can be newer than the latest complete daily bar.</p>`)
    };
    $("content").innerHTML=warning+pages[view]();
    if(document.querySelector("canvas")) drawChart();
    return;
  }
  const pages={
    overview:()=>summary(s)+`<div class="grid">${chart("Price and volume",buttons(["Candles","Line"],chartMode,"mode"))}${forecast()}</div>`+comparison(),
    analytics, forecast:()=>`<div class="grid">${chart("Actual vs. predicted · backtest")}${forecast()}</div>`+explanation(),
    performance:()=>comparison()+outcomes(), compare:peerView, research, methodology
  };
  const gap=s.missing.length?`<p class="notice">Missing delayed sessions · ${s.missing.slice(-6).map(date).join(", ")}. Only verified closes are shown.</p>`:"";
  $("content").innerHTML=gap+pages[view]();
  const marker=document.querySelector(".track i");
  const f=data.model.projection;
  if(marker) marker.style.left=Math.min(100,Math.max(0,100*(f.point-f.low)/(f.high-f.low||1)))+"%";
  if($("peer")){
    $("peer").value=other.value;
    $("peer").onchange=()=>{other.value=$("peer").value;load()};
  }
  if($("question")) $("question").onsubmit=ask;
  if(document.querySelector("canvas")) drawChart();
}
$("content").onclick=e=>{
  const b=e.target.closest("button");
  if(!b) return;
  if(b.dataset.model){$("model").value=b.dataset.model;load()}
  if(b.dataset.mode){chartMode=b.dataset.mode;render()}
  if(b.dataset.overlay){overlay=b.dataset.overlay;render()}
  if(b.dataset.question) document.querySelector("textarea").value=b.dataset.question;
};
window.onhashchange=()=>{render();window.scrollTo(0,0)};
load();
