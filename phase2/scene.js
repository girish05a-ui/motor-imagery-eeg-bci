import {bays,draw} from "./warehouse.js";
const $=id=>document.getElementById(id);
const models=["csp_lda","eegnet","cnn_lstm"];
const names=["CSP + LDA","EEGNet","CNN + LSTM"];
const colors=["#63c9ff","#65efca","#c2a0ff"];
const correct={A08:[116,175,115],A09:[119,148,93]};
const cues=["Left hand","Right hand","Both feet","Tongue"];
const actions=["Left","Right","Forward","Stop"];
function wave(data,progress){
  const c=$("wave"),ctx=c.getContext("2d");
  const w=c.width=c.clientWidth*2,h=c.height=c.clientHeight*2;
  const left=115,span=w-left;
  ctx.fillStyle="#18344a";ctx.fillRect(left+span/8,0,span*.75,h);
  const scale=Math.max(1,...(data||[]).flat().map(Math.abs));
  colors.forEach((color,i)=>{
    const y=h*(i+.5)/3;
    ctx.fillStyle=color;ctx.font="bold 24px system-ui";
    ctx.fillText(["C3","Cz","C4"][i],2,y);
    ctx.font="18px system-ui";
    if(data)ctx.fillText("±"+Math.ceil(scale),2,y+20);
    ctx.fillStyle="#426079";ctx.fillRect(left,y,span,1);
    ctx.beginPath();ctx.lineWidth=2;ctx.strokeStyle=color;
    if(data){
      const offset=data[i].length===750?125:0;
      for(let j=0;j<data[i].length*progress;j++){
        ctx.lineTo(left+(j+offset)*span/1000,y-data[i][j]*h/(7*Math.ceil(scale)));
      }
    }
    ctx.stroke();
  });
  ctx.fillStyle="white";ctx.fillRect(left+span*progress,0,2,h);
}
let busy=false,auto=false,last=null,queue=[],timer;
let signals;
function step(index){
  Array.from($("steps").children).forEach((node,i)=>node.classList.toggle("active",i===index));
}
function inspect(){
  if(signals)wave(signals[$("trace").selectedIndex],1);
}
$("trace").onchange=inspect;
function reset(){
  signals=null;
  step(0);
  $("trace").selectedIndex=0;
  $("trace").disabled=true;
  bays.forEach(bay=>bay.move(undefined,0));
  $("cards").innerHTML=names.map((n,i)=>`<article style="--accent:${colors[i]}">${n}<strong>Waiting</strong><small>${(correct[$("person").value][i]/288*100).toFixed(2)}% accuracy</small></article>`).join("");
  $("cue").textContent="Recorded cue hidden";
  $("timing").textContent="Frozen models · A01–A07 development";
  $("status").textContent="Ready · Select a random trial";
  wave(null,0);draw();
}
function animate(ms,paint){
  return new Promise(resolve=>{
    const start=performance.now();
    function frame(now){
      const t=Math.min(1,Math.max(0,(now-start)/ms));
      paint(t);
      if(t<1)requestAnimationFrame(frame);else resolve();
    }
    requestAnimationFrame(frame);
  });
}
function stop(){
  auto=false;clearTimeout(timer);$("auto").textContent="Auto play";
}
async function run(repeat=false){
  if(busy)return;
  clearTimeout(timer);
  busy=true;
  for(const id of ["person","next","repeat"])$(id).disabled=true;
  reset();
  const person=$("person").value;
  if(!queue.length)queue=Array.from({length:288},(_,i)=>i);
  if(!repeat)last=queue.splice(Math.floor(Math.random()*queue.length),1)[0];
  const title=person+" · Trial "+(last+1);
  try{
    $("status").textContent=title+" · Running three models…";
    const response=await fetch("/trial/"+person+"/"+last);
    if(!response.ok)throw Error("Inference failed");
    const data=await response.json();
    $("status").textContent=title+" · Replaying recorded signal";
    await animate(4000,t=>wave(data.microvolts,t));
    signals=[data.microvolts,data.filtered,data.filtered.map(row=>row.slice(125,875)),data.normalized];
    for(const [i,name] of ["Band-pass filtered","Central three seconds","Training statistics applied","Decoding complete"].entries()){
      step(i+1);
      $("status").textContent=title+" · "+name;
      $("trace").selectedIndex=Math.min(3,i+1);
      inspect();
      await new Promise(resolve=>setTimeout(resolve,800));
    }
    $("trace").disabled=false;
    $("timing").textContent="Preprocessing + weight loading + inference · "+data.ms+" ms";
    const commands=models.map(m=>data.predictions[m]);
    const results=document.querySelectorAll("strong");
    commands.forEach((a,i)=>results[i].textContent=actions[a]);
    $("status").textContent=title+" · Executing predictions";
    step(5);
    await animate(2300,t=>{
      commands.forEach((a,i)=>bays[i].move(a,t));
      draw();
    });
    step(6);
    $("cue").textContent="Recorded cue · "+cues[data.cue]+" → "+actions[data.cue];
    commands.forEach((a,i)=>{
      const hit=a===data.cue;
      results[i].textContent+=hit?" · Correct":" · Incorrect";
      results[i].style.color=hit?"#65efca":"#ffa49b";
    });
    $("status").textContent=title+" · Complete";
  }catch(error){
    stop();$("status").textContent="Replay failed · Check the Python server and retry";
    console.error(error);
  }finally{
    busy=false;
    for(const id of ["person","next","repeat"])$(id).disabled=false;
    if(auto)timer=setTimeout(()=>run(),3000);
  }
}
$("person").onchange=()=>{stop();queue=[];last=null;$("repeat").disabled=true;reset()};
$("next").onclick=()=>run();
$("repeat").onclick=()=>run(true);
$("auto").onclick=()=>{
  if(auto)return stop();
  auto=true;$("auto").textContent="Stop after trial";run();
};
window.addEventListener("resize",draw);
reset();
