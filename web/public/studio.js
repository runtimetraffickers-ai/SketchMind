const $ = id => document.getElementById(id);
const icons = {
  history:'M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v5l3 2',
  help:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M9 9a3 3 0 1 1 5 2c-2 1-2 2-2 3m0 3h.01',
  scan:'M3 8V4h5m8 0h5v4m0 8v4h-5m-8 0H3v-4m0-4h18M9 9l3-2 3 2m-6 6 3 2 3-2',
  stars:'M10 4Q10 13 2 14Q10 14 10 22Q11 14 19 14Q11 13 10 4ZM18 2v7m-3.5-3.5h7',
  grid:'M3 3h7v7H3ZM14 3h7v7h-7ZM3 14h7v7H3Zm11 0h7v7h-7Z',
  layers:'m12 3 10 5-10 5L2 8Zm-10 9 10 5 10-5M2 16l10 5 10-5',
  blend:'M15 12a6.5 6.5 0 1 1-13 0 6.5 6.5 0 1 1 13 0Zm7 0a6.5 6.5 0 1 1-13 0 6.5 6.5 0 1 1 13 0Z',
  upload:'M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5',
  download:'M12 3v13m-5-5 5 5 5-5M4 15v5h16v-5',
  pen:'m4 16-1 5 5-1L21 7l-4-4ZM14 6l4 4',
  eraser:'m3 14 11-11 7 7-11 11H9ZM7 10l7 7m-4 4h11',
  undo:'M8 4 3 9l5 5M3 9h11a6 6 0 0 1 0 12h-3',
  redo:'m16 4 5 5-5 5m5-5H10a6 6 0 0 0 0 12h3',
  plus:'M12 4v16M4 12h16',close:'M5 5l14 14M19 5 5 19',
  trash:'M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7',
  cat:'M4 11 3 3l6 4q3-1 6 0l6-4-1 8q3 10-8 10T4 11Zm5 1v1m6-1v1m-4 3h2m-6 0-6-1m16 1 6-1',
  dog:'M6 5q6-3 12 0l4 7q0 3-4 1 1 8-6 8t-6-8q-4 2-4-1Zm0 0v8m12-8v8m-9-3v1m6-1v1m-4 4h2l-1 1z',
  airplane:'m10 9 1-6q1-2 2 0l1 6 8 5v2l-8-2v4l2 3-4-1-4 1 2-3v-4l-8 2v-2z',
  car:'m3 12 3-6h12l3 6v6H3Zm0 0h18M6 15h2m8 0h2M6 18v2m12-2v2',
  house:'m2 11 10-9 10 9M5 9v12h14V9M10 21v-7h4v7',
  flower:'M12 5Q17-1 17 7Q25 8 17 12Q18 19 12 14Q5 19 7 12Q0 8 7 7Q7-1 12 5ZM12 14v8l5-4M14 9a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  fish:'M7 12Q15 1 22 12Q15 23 7 12L2 7v10zM17 11h.1',
  tree:'M9 16Q0 16 6 8Q7 2 12 2T18 8Q24 16 15 16ZM12 10v12m-3 0h6'
};
const icon = name => '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+icons[name]+'"/></svg>';
document.querySelectorAll('[data-icon]').forEach(el=>el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon)));
for(let i=0;i<33;i++){
  const y = 50 + i*2.6;
  const line=document.createElementNS('http://www.w3.org/2000/svg','path');
  line.setAttribute('d', 'M105 178 C220 '+(190-i*5)+' 240 '+(-55+i*6)+' 324 '+y+' S445 '+(202-i*8)+' 492 '+(i*6-40));
  line.setAttribute('fill','none');line.setAttribute('stroke',i%6?'#c2a1ff':'#e7daff');
  line.setAttribute('opacity',.24+i*.012);line.setAttribute('stroke-width',.9);
  $('waves').append(line);
}

const modes={
 predict:['Recognition','Recognize sketch','Draw an object and see what the model recognizes.'],
 generate:['New sketches','Generate sketches','Choose a category to create fresh drawings from random noise.'],
 variations:['Variations','Create variations','Keep the shape of your drawing and explore different versions.'],
 reconstruct:['Reconstruction','Reconstruct sketch','See how the model redraws your sketch from its compressed form.'],
 interpolate:['Blend sketches','Blend sketches','Draw two objects of the same category on A and B. Blend between them.']
};
const canvas=$('canvas'), ctx=canvas.getContext('2d');
const boards=[{past:[],future:[]},{past:[],future:[]}];
let active=0,tool='pen',mode='predict',category='cat',ready=false,revision=0,busy=false;
let pointer=null,previous=null,timer,connecting=false;
let historyList=[];
const board=()=>boards[active];
const current=()=>board().past.at(-1);
const snapshot=()=>canvas.toDataURL('image/png');
const memory={generate:80,variations:30};
function note(text,error=false){
 $('message').textContent=text;
 $('message').classList.toggle('error',error);
}
function updateTools(){
 $('undo').disabled=board().past.length<2;
 $('redo').disabled=!board().future.length;
 $('sample').hidden=!current()?.example;
 $('fresh').hidden=!current()?.example;
 $('blank').hidden=!!current()?.image;
 $('download').disabled=!current()?.image;
 $('clear').disabled=!current()?.image;
}
function fitImage(image){
 const scale=Math.min(canvas.width/image.width,canvas.height/image.height);
 const w=image.width*scale,h=image.height*scale;
 ctx.drawImage(image,(canvas.width-w)/2,(canvas.height-h)/2,w,h);
}
function restore(){
 ctx.clearRect(0,0,canvas.width,canvas.height);
 if(current()?.image)fitImage(current().image);
 updateTools();
}
function sizeCanvas(){
 const w=canvas.clientWidth,h=canvas.clientHeight;
 if(!w||!h)return;
 const scale=1024/Math.max(w,h);
 canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale);
 restore();
}
function record(empty=false,example=false){
 let image=null;
 if(!empty){
   image=document.createElement('canvas');
   image.width=canvas.width;image.height=canvas.height;
   image.getContext('2d').drawImage(canvas,0,0);
 }
 board().past.push({image,example});
 if(board().past.length>16)board().past.shift();
 board().future=[];
 updateTools();
}
function exampleCat(){
 const w=canvas.width,h=canvas.height,scale=Math.min(w,h)/500;
 ctx.save();ctx.translate(w/2,h/2-6);ctx.scale(scale,scale);
 ctx.lineWidth=10;ctx.lineJoin='round';ctx.lineCap='round';ctx.strokeStyle='#171724';
 const strokes=[
 'M-120 -47 Q-143 -105 -134 -155 Q-126 -167 -66 -111 Q-21 -123 27 -111 Q82 -169 91 -158 Q99 -114 85 -54 C136 52 0 61 -63 49 Q-158 35 -120 -47',
 'M-83 -18 Q-72 -36 -57 -18 M12 -19 Q24 -38 38 -20',
 'M-36 -5 L-18 -5 L-27 3 Z M-27 3 Q-34 23 -50 11 M-27 3 Q-21 24 -4 10',
 'M-100 -2l-57 -12 M-99 11l-58 9 M62 -4l53 -16 M61 9l58 8',
 'M-80 49 Q-115 87 -119 139 Q-121 169 -86 163 L49 164 Q87 164 78 130 Q75 81 35 47',
 'M-62 92l-6 44 Q-94 162 -51 163 L-32 161 L-27 114 M9 96l-1 40 Q-17 163 15 164 L41 162',
 'M80 145 Q158 160 174 93 C187 41 140 32 136 72 Q127 113 75 112',
 'M-198 -101 Q-196 -123 -181 -126 Q-198 -127 -201 -149 Q-205 -128 -218 -125 Q-201 -119 -198 -101',
 'M152 -68 Q157 -96 176 -100 Q154 -103 150 -131 Q149 -102 127 -99 Q149 -94 152 -68',
 'M-156 168 Q-70 175 112 169'
 ];
 strokes.forEach((s,i)=>{ctx.lineWidth=i>6?6:9;ctx.stroke(new Path2D(s))});
 ctx.restore();record(false,true);
}
function setTool(t){
 tool=t;
 for(const k of ['pen','eraser'])$(k).setAttribute('aria-pressed',k===tool);
 canvas.style.cursor=t==='pen'?'crosshair':'cell';
}
function point(e){
 const box=canvas.getBoundingClientRect();
 return [(e.clientX-box.left)*canvas.width/box.width,(e.clientY-box.top)*canvas.height/box.height];
}
function stroke(e){
 const next=point(e);
 ctx.save();
 ctx.globalCompositeOperation=tool==='pen'?'source-over':'destination-out';
 ctx.lineCap='round';ctx.lineJoin='round';ctx.lineWidth=Number($('width').value)*(tool==='pen'?1:2.5);
 ctx.strokeStyle='#171724';ctx.beginPath();ctx.moveTo(...previous);ctx.lineTo(...next);ctx.stroke();
 ctx.restore();previous=next;
}
canvas.onpointerdown=e=>{
 if(pointer!==null||e.button!==0)return;
 if(current()?.example && tool==='pen'){ctx.clearRect(0,0,canvas.width,canvas.height)}
 pointer=e.pointerId;canvas.setPointerCapture(pointer);
 previous=point(e);previous[0]+=.01;stroke(e);
 $('blank').hidden=$('sample').hidden=$('fresh').hidden=true;
 revision++;clearTimeout(timer);
};
canvas.onpointermove=e=>{if(e.pointerId===pointer)stroke(e)};
function end(e){
 if(e.pointerId!==pointer)return;
 pointer=null;
 let empty=false;
 if(tool==='eraser'){
   const pixels=ctx.getImageData(0,0,canvas.width,canvas.height).data;
   empty=true;for(let i=3;i<pixels.length;i+=4)if(pixels[i]>35){empty=false;break}
 }
 record(empty);changed();
}
canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=end;
$('pen').onclick=()=>setTool('pen');$('eraser').onclick=()=>setTool('eraser');
$('width').oninput=()=>{$('px').textContent=$('width').value+' px'};
$('undo').onclick=()=>{if(board().past.length>1){board().future.push(board().past.pop());restore();changed()}};
$('redo').onclick=()=>{if(board().future.length){board().past.push(board().future.pop());restore();changed()}};
$('fresh').onclick=$('clear').onclick=()=>{ctx.clearRect(0,0,canvas.width,canvas.height);record(true);setTool('pen');changed()};
$('upload').onclick=()=>$('file').click();
async function insert(src){
 const img=new Image();img.src=src;await img.decode();
 if(img.width*img.height>16000000)throw Error('Please choose a smaller image.');
 ctx.clearRect(0,0,canvas.width,canvas.height);fitImage(img);record();setTool('pen');changed();
}
$('file').onchange=async e=>{
 const f=e.target.files[0];e.target.value='';
 if(!f)return;
 if(!['image/png','image/jpeg'].includes(f.type)||f.size>8000000)return note('Choose a PNG or JPEG under 8 MB.',true);
 const url=URL.createObjectURL(f);
 try{await insert(url)}catch{note('Could not open this image. Use a smaller PNG or JPEG.',true)}
 finally{URL.revokeObjectURL(url)}
};
function paperImage(source){
 const out=document.createElement('canvas');out.width=source.width;out.height=source.height;
 const c=out.getContext('2d');c.fillStyle='white';c.fillRect(0,0,out.width,out.height);
 c.drawImage(source,0,0);return out.toDataURL();
}
$('download').onclick=()=>{
 const a=document.createElement('a');a.href=paperImage(canvas);a.download='sketchmind.png';a.click();
};
function switchBoard(index){
 active=index;
 $('a').setAttribute('aria-pressed',index===0);$('b').setAttribute('aria-pressed',index===1);
 restore();changed();
}
$('a').onclick=()=>switchBoard(0);$('b').onclick=()=>switchBoard(1);
document.onkeydown=e=>{
 if($('modal').open||['INPUT','SELECT'].includes(e.target.tagName))return;
 const key=e.key.toLowerCase();
 if((e.ctrlKey||e.metaKey)&&key==='z'){e.preventDefault();$(e.shiftKey?'redo':'undo').click()}
 else if(!e.metaKey&&!e.ctrlKey&&key==='e')setTool('eraser');
 else if(!e.metaKey&&!e.ctrlKey&&key==='p')setTool('pen');
};

function showPrediction(result){
 $('winner').textContent=result?.category||'—';
 $('confidence').textContent=result?result.confidence.toFixed(2)+'% confidence':'Waiting for a prediction';
 $('bars').replaceChildren();
 const rows=result?.top_three||Array.from({length:3},()=>({category:'—',confidence:0}));
 rows.forEach(item=>{
   const row=document.createElement('div');row.className='row rank';row.textContent=item.category;
   const value=document.createElement('span');value.textContent=result?item.confidence.toFixed(2)+'%':'—';
   row.append(value);
   const track=document.createElement('div');track.className='track';
   const fill=document.createElement('div');fill.style.width=item.confidence+'%';track.append(fill);
   $('bars').append(row,track);
 });
}
function refreshButton(){
 $('run').disabled=busy||!ready;
 $('run').innerHTML=icon(ready?document.querySelector('[data-mode="'+mode+'"]').dataset.icon:'history')+
 (busy?'Working…':ready?modes[mode][1]:connecting?'Connecting…':'Reconnect');
 if(!ready&&!connecting)$('run').disabled=false;
}
function changed(){
 revision++;clearTimeout(timer);
 $('gallery').hidden=true;$('gallery').replaceChildren();
 if(mode==='predict')showPrediction(null);
 if(!ready)return;
 note(mode==='predict'?'Draw with dark strokes on a light background.':mode==='generate'?'Generation uses the selected category only.':mode==='interpolate'?'Use A and B to set the start and end drawings.':'Select the category that matches your sketch.');
 if(mode==='predict'&&current()?.image)timer=setTimeout(()=>run(true),550);
}
function selectCategory(name){
 category=name;
 for(const b of $('categories').children)b.setAttribute('aria-pressed',b.dataset.name===name);
}
function buildCategories(list){
 $('categories').replaceChildren();
 list.forEach(name=>{
   const b=document.createElement('button');
   b.dataset.name=name;b.innerHTML=icons[name]?icon(name):'';b.append(document.createTextNode(name));
   b.onclick=()=>{selectCategory(name);changed()};$('categories').append(b);
 });
 selectCategory(list.includes(category)?category:list[0]);
}
function setMode(next){
 mode=next;
 for(const tab of $('modes').children)tab.setAttribute('aria-pressed',tab.dataset.mode===mode);
 $('resultTitle').textContent=modes[mode][0];$('hint').textContent=modes[mode][2];
 $('model').textContent=mode==='predict'?'CNN':'CVAE';
 $('prediction').hidden=mode!=='predict';$('settings').hidden=mode==='predict';
 $('creativityGroup').hidden=!(mode in memory);
 $('switcher').hidden=mode!=='interpolate';
 $('countGroup').hidden=mode==='reconstruct';
 $('countLabel').textContent=mode==='interpolate'?'Blend steps':'Drawings';
 $('count').options[0].disabled=mode==='interpolate';
 $('count').value=mode==='interpolate'?'6':'4';
 if(mode in memory){$('creativity').value=memory[mode];$('amount').textContent=memory[mode]+'%'}
 if(mode!=='interpolate')switchBoard(0);else changed();
 refreshButton();
}
for(const tab of $('modes').children)tab.onclick=()=>setMode(tab.dataset.mode);
$('creativity').oninput=()=>{
 memory[mode]=Number($('creativity').value);$('amount').textContent=memory[mode]+'%';changed()
};
$('count').onchange=changed;

function tile(src,name){
 const div=document.createElement('div');div.className='tile';
 const open=document.createElement('button');open.title='Use on canvas';
 const img=document.createElement('img');img.src=src;img.alt='Use '+name+' on canvas';
 open.append(img);open.onclick=async()=>{
   $('modal').close();await insert(src);
   if(mode==='generate')setMode('variations');
   if(innerWidth<781)canvas.scrollIntoView({block:'center'});
 };
 const link=document.createElement('a');link.href=src;link.download='sketchmind-'+name+'.png';
 link.textContent='Save ↓';div.append(open,link);return div;
}
function remember(src,name){
 historyList.unshift({src,name});historyList=historyList.slice(0,32);
}
async function api(endpoint,payload){
 const controller=new AbortController();
 const timeout=setTimeout(()=>controller.abort(),45000);
 try{
   const options={signal:controller.signal,cache:'no-store'};
   if(payload){options.method='POST';options.headers={'Content-Type':'application/json'};options.body=JSON.stringify(payload)}
   const response=await fetch('/api/'+endpoint,options);
   if(!response.headers.get('content-type')?.includes('application/json'))throw Error('Open the studio through FastAPI, not a static file server.');
   const data=await response.json();
   if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:'Check the drawing and settings.');
   return data;
 }catch(err){
   if(err.name==='AbortError')throw Error('The model took too long. Try reconnecting.');
   if(err instanceof TypeError)throw Error('Cannot reach the API. Check the server and reconnect.');
   throw err;
 }finally{clearTimeout(timeout)}
}
async function connect(){
 if(connecting||busy)return;
 connecting=true;ready=false;
 $('status').className='status';$('status').querySelector('span').textContent='Connecting';
 refreshButton();note('Loading your ONNX models…');
 try{
   const data=await api('health');
   ready=true;buildCategories(data.categories);
   $('meta').textContent=data.categories.length+' categories';
   $('status').className='status online';$('status').querySelector('span').textContent='Online';
   changed();
 }catch(err){
   $('status').className='status offline';$('status').querySelector('span').textContent='Offline';
   note(err.message,true);
 }finally{connecting=false;refreshButton()}
}
async function run(auto=false){
 if(!ready){if(!auto)connect();return}
 if(busy){if(auto)timer=setTimeout(()=>run(true),300);return}
 clearTimeout(timer);
 if(mode!=='generate'&&!current()?.image)return note('Draw or upload a sketch first.',true);
 if(mode==='interpolate'&&boards.some(b=>!b.past.at(-1)?.image))return note('Add a sketch to both canvas A and canvas B.',true);
 const id=revision;
 let payload={category,count:Number($('count').value),creativity:Number($('creativity').value)/100};
 if(mode==='predict')payload={image:snapshot()};
 else if(mode==='interpolate'){
   payload.image=paperImage(boards[0].past.at(-1).image);
   payload.image2=paperImage(boards[1].past.at(-1).image);
 }else if(mode!=='generate')payload.image=snapshot();
 busy=true;refreshButton();note('Running '+$('model').textContent+'…');
 try{
   const result=await api(mode,payload);
   if(id!==revision)return;
   if(mode==='predict'){
     showPrediction(result);selectCategory(result.category);
     if(!auto)remember(paperImage(canvas),result.category);
     note(result.confidence<50?'Low confidence. Try a larger outline or clearer strokes.':'Try Variations to redraw this sketch in a few different ways.');
   }else{
     $('gallery').replaceChildren();$('gallery').hidden=false;
     $('gallery').style.gridTemplateColumns='repeat('+Math.min(4,result.images.length)+',1fr)';
     result.images.forEach((src,i)=>{
       const name=result.category+'-'+(i+1);
       $('gallery').append(tile(src,name));remember(src,name);
     });
     note('Select a result to edit it on the canvas, or save its PNG.');
   }
 }catch(err){if(id===revision)note(err.message,true)}
 finally{busy=false;refreshButton()}
}
$('run').onclick=()=>run();$('status').onclick=connect;
function dialog(title){
 $('dialogTitle').textContent=title;$('body').replaceChildren();$('modal').showModal();
}
$('close').onclick=()=>$('modal').close();
$('modal').onclick=e=>{if(e.target===$('modal')&&e.clientX<$('modal').getBoundingClientRect().left)$('modal').close()};
$('history').onclick=()=>{
 dialog('Session history');
 const p=document.createElement('p');p.textContent=historyList.length?'Select a drawing to edit it. This tab remembers the last 32 results until you reload.':'Your generated sketches and manually recognized drawings will appear here until you reload.';
 const grid=document.createElement('div');grid.className='historyGrid';
 historyList.forEach(item=>grid.append(tile(item.src,item.name)));$('body').append(p,grid);
 if(historyList.length){
   const clear=document.createElement('button');clear.textContent='Clear history';clear.onclick=()=>{historyList=[];$('modal').close()};$('body').append(clear);
 }
};
$('help').onclick=()=>{
 dialog('Studio guide');
 $('body').innerHTML='<p><strong>Recognize</strong> · Start a pen stroke to replace the example. The CNN checks your drawing when you pause. It always chooses among the eight trained categories.</p><p><strong>Generate</strong> · Pick a category. Higher creativity adds more variation to the random input.</p><p><strong>Variations</strong> · The model starts from your drawing. The slider changes how far the new sketches move from it.</p><p><strong>Reconstruct</strong> · See the details the encoder and decoder preserve. All model images use 28 × 28 pixels internally.</p><p><strong>Blend</strong> · Draw on A, switch to B and draw a second sketch of the same category. The endpoints are reconstructions.</p><p><strong>Shortcuts</strong> · P for pen, E for eraser, Ctrl + Z to undo, Ctrl + Shift + Z to redo.</p><p>Drawings are sent to this server for inference. This app keeps your session history in browser memory.</p>';
};
boards[0].past.push({image:null});boards[1].past.push({image:null});
sizeCanvas();exampleCat();
new ResizeObserver(sizeCanvas).observe(canvas);
buildCategories(['cat','dog','airplane','car','house','flower','fish','tree']);
showPrediction(null);connect();
