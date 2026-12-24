'use strict';
const $ = id => document.getElementById(id);
const measures = {
  pm25: ['PM₂.₅', 'µg/m³'], traffic_flow: ['Traffic flow', 'vehicles/h'],
  avg_speed_kmh: ['Speed', 'km/h'], temp_c: ['Temperature', '°C'],
  humidity: ['Humidity', '%'], rain_mm: ['Rainfall', 'mm']
};
const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length;
const avg = (rows, field) => mean(rows.map(row => row[field]));
const mae = (rows, field) => mean(rows.map(row => Math.abs(row[field] - row.actual)));
const formatTime = t => Number(t.slice(8,10)) + ' Jan · ' + t.slice(11,16);
const fixed = n => n.toFixed(2);
let cities, historyRows, testRows, active = [], testing = false, selected = 0, csvUrl;

// Both fixed project exports contain only simple names, ISO dates and numbers.
async function read(file) {
  const response = await fetch(file);
  if (!response.ok) throw Error('Missing dataset');
  const lines = (await response.text()).trim().split(/\r?\n/);
  const keys = lines.shift().split(',');
  return lines.map(line => {
    const row = {};
    line.split(',').forEach((v,i) => {
      row[keys[i]] = ['city','timestamp','date'].includes(keys[i]) ? v : Number(v);
    });
    if (!row.timestamp) row.timestamp = row.date + 'T' + String(row.hour).padStart(2,'0') + ':00:00';
    return row;
  }).sort((a,b) => a.timestamp.localeCompare(b.timestamp));
}
function makeTable(id, headers, rows) {
  const table = $(id);
  table.replaceChildren();
  const header = table.createTHead().insertRow();
  for (const label of headers) {
    const th = document.createElement('th');
    th.textContent = label;
    th.scope = 'col';
    header.append(th);
  }
  const body = table.createTBody();
  for (const cells of rows) {
    const tr = body.insertRow();
    if (cells[0] === $('city').value) tr.className = 'selected';
    for (const value of cells) tr.insertCell().textContent = value;
  }
}
function series() {
  return testing ? [['actual','Observed','#086e68'],['forecast','Forest','#c84b24'],
    ['persistence','Last hour','#798698']] : [[$('metric').value, measures[$('metric').value][0],'#086e68']];
}
function chart() {
  if (!active.length) return;
  const box = $('chart'), W = box.clientWidth, H = box.clientHeight;
  const cols = series(), unit = testing ? 'µg/m³' : measures[$('metric').value][1];
  const values = cols.flatMap(([key]) => active.map(row => row[key]));
  const step = Math.max(0.5, Math.ceil((Math.max(...values) - Math.min(...values))/4 * 2)/2);
  const low = Math.floor(Math.min(...values)/step)*step;
  const ticks = Math.ceil((Math.max(...values)-low)/step) || 1;
  const dx = (W-61)/(active.length-1);
  const x = i => 40 + i*dx, y = n => H-37 - (n-low)/(step*ticks)*(H-51);
  let svg = '<svg aria-hidden="true" style="font:12px system-ui;fill:#536965">';
  for (let j=0; j<=ticks; j++) {
    const n = low+j*step;
    svg += '<path stroke="#e3ebe7" d="M40 '+y(n)+'H'+(W-21)+'"/><text x="32" y="'+(y(n)+4)+'" text-anchor="end">'+n+'</text>';
  }
  const stride = active.length === 24 ? (W<540 ? 6 : 3) : 24*Math.ceil(active.length/24/Math.max(3,Math.floor((W-50)/68)));
  for (let i=0;i<active.length;i+=stride) {
    const stamp = active[i].timestamp;
    const label = active.length<=24 ? stamp.slice(11,16) : formatTime(stamp).replace(' · 00:00','');
    svg += '<text x="'+x(i)+'" y="'+(H-10)+'" text-anchor="middle">'+label+'</text>';
  }
  for (const [key,,color] of [...cols].reverse()) {
    const path = active.map((row,i) => x(i).toFixed(2)+','+y(row[key]).toFixed(2)).join(' ');
    if (!testing) svg+='<defs><linearGradient id="wash" x2="0" y2="1"><stop stop-color="#43ac97" stop-opacity=".25"/><stop offset="1" stop-color="#43ac97" stop-opacity=".02"/></linearGradient></defs><polygon fill="url(#wash)" points="40,'+(H-37)+' '+path+' '+(W-21)+','+(H-37)+'"/>';
    svg += '<polyline fill="none" points="'+path+'" stroke="'+color+'" stroke-linejoin="round" stroke-width="'+(key==='persistence'?1.6:2.25)+'" '+(key==='persistence'?'stroke-dasharray="4 4"':'')+'/>';
  }
  box.innerHTML = svg+'<g id="focus"></g></svg>';
  function move(i) {
    selected = Math.min(active.length-1,Math.max(i,0));
    const row = active[selected];
    $('focus').innerHTML = '<path stroke="#486768" stroke-dasharray="3 3" d="M'+x(selected)+' 10V'+(H-37)+'"/>'+cols.map(([k,,c])=>'<circle cx="'+x(selected)+'" cy="'+y(row[k])+'" r="4.5" fill="'+c+'" stroke="white" stroke-width="2"/>').join('');
    $('point').replaceChildren();
    const time = document.createElement('b');
    time.textContent = formatTime(row.timestamp);
    $('point').append(time);
    for (const [field,label] of cols) {
      const span = document.createElement('span');
      span.textContent = label+' '+Number(row[field].toFixed(2))+' '+unit;
      $('point').append(span);
    }
  }
  box.onpointerdown = box.onpointermove = e => move(Math.round((e.clientX-box.getBoundingClientRect().left-40)/dx));
  box.onkeydown = e => {
    if (['ArrowLeft','ArrowRight'].includes(e.key)) {
      e.preventDefault();
      move(selected + (e.key==='ArrowLeft' ? -1 : 1));
    }
  };
  move(selected);
}
function render() {
  const city = $('city').value, field = $('metric').value, [label,unit] = measures[field];
  const data = name => (testing ? testRows : historyRows).filter(r=>r.city===name).slice(testing?0:-24*Number($('range').value));
  active = data(city);
  selected = active.length-1;
  const model = testing && mae(active,'forecast'), base = testing && mae(active,'persistence');
  const stats = testing ? [
    ['Forest MAE',fixed(model),unitForPM()],['Last-hour MAE',fixed(base),unitForPM()],
    ['Largest forest error',fixed(Math.max(...active.map(r=>Math.abs(r.forecast-r.actual)))),unitForPM()],['Forecasts',active.length,'hours']
  ] : [['Mean PM₂.₅',avg(active,'pm25').toFixed(1),unitForPM()],['Mean speed',avg(active,'avg_speed_kmh').toFixed(1),'km/h'],
    ['Peak traffic',Math.max(...active.map(r=>r.traffic_flow)),'vehicles/h'],['Total rainfall',active.reduce((sum,r)=>sum+r.rain_mm,0).toFixed(1),'mm']];
  $('stats').innerHTML = stats.map(([key,v,u])=>'<div class="stat"><p>'+key+'</p><strong>'+v+'</strong><span>'+u+'</span></div>').join('');
  $('rangeLabel').hidden = $('metricLabel').hidden = testing;
  $('history').setAttribute('aria-pressed',String(!testing));
  $('test').setAttribute('aria-pressed',String(testing));
  $('title').textContent = testing ? 'Next-hour PM₂.₅ in '+city : label+' in '+city;
  $('caption').textContent = Number(active[0].timestamp.slice(8,10))+(active.length>24?'–14':'')+' January 2025 · '+(testing?'µg/m³':unit)+' · Hourly';
  $('legend').innerHTML = testing ? series().map(([,label,c])=>'<span style="--key:'+c+'">'+label+'</span>').join('') : '';
  $('context').textContent = testing?'FORECAST PERFORMANCE':'CITY PROFILE';
  const max = Math.max(...active.map(r=>r[field]));
  const peak = active.find(r=>r[field]===max);
  $('headline').textContent = testing ? (model<base?'The forest reduced error':model>base?'The last reading performed better':'The methods tied') : 'Peak '+label.toLowerCase()+' · '+max+' '+unit;
  $('note').textContent = testing ? 'In '+city+', the forest’s average error was '+fixed(Math.abs(base-model))+' µg/m³ '+(model<=base?'below':'above')+' the last-hour benchmark over 72 hourly predictions. Each prediction used observations up to the preceding hour.' : 'The highest reading first occurred on '+formatTime(peak.timestamp).replace(' · ',' at ')+'. The average across these '+active.length+' hours was '+fixed(avg(active,field))+' '+unit+'. Switch to Forecast check to compare predictions with observed PM₂.₅.';
  makeTable('comparison',testing?['City','Forest MAE','Last-hour MAE']:['City','Mean','Min','Max'],cities.map(name=>{
    const rows = data(name), values = rows.map(r=>r[field]);
    return testing?[name, fixed(mae(rows,'forecast')),fixed(mae(rows,'persistence'))]:[name,fixed(mean(values)),Math.min(...values),Math.max(...values)];
  }));
  const cols = testing?['actual','forecast','persistence']:Object.keys(measures);
  const headings = ['Hour',...(testing?['Observed','Forest','Last hour']:cols.map(k=>measures[k].join(' · ')))];
  makeTable('raw',headings,active.map(r=>[formatTime(r.timestamp),...cols.map(k=>Number(r[k].toFixed(2)))]));
  const csv = [['city','timestamp',...cols],...active.map(r=>[r.city,r.timestamp,...cols.map(k=>r[k])])].map(row=>row.join(',')).join('\r\n');
  if(csvUrl) URL.revokeObjectURL(csvUrl);
  csvUrl = URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
  $('csv').href = csvUrl;
  $('csv').download = city+'-'+(testing?'forecast':'observations')+'.csv';
  chart();
}
function unitForPM() {return measures.pm25[1];}
async function init() {
  [historyRows,testRows] = await Promise.all([read('data/raw/city_timeseries.csv'),read('web/holdout.csv')]);
  cities = [...new Set(historyRows.map(r=>r.city))].sort();
  for (const name of cities) $('city').add(new Option(name,name));
  $('city').value = 'Nairobi';
  for(const [id,[label]] of Object.entries(measures)) $('metric').add(new Option(label,id));
  ['city','range','metric'].forEach(key=>$(key).onchange=render);
  $('test').onclick = ()=>{testing=true;render();};
  $('history').onclick = ()=>{testing=false;render();};
  $('dashboard').hidden = false;
  render();
  $('loading').hidden = true;
  new ResizeObserver(chart).observe($('chart'));
}
init().catch(error=>{
  $('dashboard').hidden = true;
  $('loading').textContent = 'Could not load the city data. Reload the page, or serve the repository over HTTP if you are using a local copy.';
  console.error(error);
});
