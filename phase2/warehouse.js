import * as T from "./three.module.min.js";
const canvas=document.getElementById("world");
const renderer=new T.WebGLRenderer({canvas,antialias:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));
renderer.setScissorTest(true);
const cube=new T.BoxGeometry();
const finishes=new Map();
function piece(parent,geo,color,x,y,z){
  if(!finishes.has(color)) finishes.set(color,new T.MeshStandardMaterial({color,roughness:.63}));
  const mesh=new T.Mesh(geo,finishes.get(color));
  mesh.position.set(x,y,z);
  parent.add(mesh);
  return mesh;
}
function box(parent,color,x,y,z,w,h,d){
  const m=piece(parent,cube,color,x,y,z);
  m.scale.set(w,h,d);
  return m;
}
function group(parent,x,y,z){
  const g=new T.Group();
  parent.add(g);
  g.position.set(x,y,z);
  return g;
}
function sign(parent,label,x,y,z,width,flat=false){
  const c=document.createElement("canvas");
  c.width=512;c.height=128;
  const ctx=c.getContext("2d");
  ctx.fillStyle="#152333";ctx.fillRect(0,0,512,128);
  ctx.fillStyle="#fff5cb";ctx.font="bold 76px Arial";ctx.textAlign="center";
  ctx.fillText(label,256,92,484);
  const map=new T.CanvasTexture(c);
  map.colorSpace=T.SRGBColorSpace;
  const m=new T.Mesh(new T.PlaneGeometry(width,width/4),new T.MeshBasicMaterial({map}));
  parent.add(m);m.position.set(x,y,z);
  if(flat)m.rotation.x=-Math.PI/2;
}
const steel=0x26384a,orange=0xf69734,white=0xe9f3fb;
function build(color,index){
  const scene=new T.Scene();
  scene.background=new T.Color(0x25384b);
  const camera=new T.PerspectiveCamera(44,1,.1,80);
  scene.add(new T.HemisphereLight(0xe9f6ff,0xc0a589,1.85));
  const light=new T.DirectionalLight(0xfff2dd,2.25);
  light.position.set(5,10,6);scene.add(light);
  box(scene,0x506477,0,-.13,0,26,.25,26);
  box(scene,0x3a4d62,0,3,-6,24,7,.2);
  for(let i=-6;i<=6;i++){
    box(scene,0x35495a,i,0,0,.013,.01,16);
    box(scene,0x35495a,0,0,i,18,.01,.013);
    box(scene,0x81919c,0,1.6+i*.19,-5.8,3.8,.16,.1);
  }
  sign(scene,"BAY 0"+(index+1),0,3.35,-5.7,3.6);
  for(const side of [-1,1]){
    box(scene,orange,side*2,1.6,-5.7,.15,3.2,.15);
    box(scene,0xffce59,side*3.45,.01,0,.075,.02,10);
    for(let r=0;r<3;r++){
      const x=side*4.25,z=-4.6+r*2.35;
      for(const end of [-1,1])box(scene,steel,x-side*.68,2,z+end*1.12,.12,4,.12);
      for(let level=0;level<3;level++){
        const y=.18+level*1.25;
        box(scene,orange,x,y,z,1.55,.12,2.35);
        for(const slot of [-1,1]){
          const h=.69+.12*((r+level+slot+2)%3);
          box(scene,level===1?0xb07849:0xd8a46b,x,y+.06+h/2,z+slot*.52,1.24,h,.94);
          box(scene,0xf4dfae,x-side*.625,y+.4,z+slot*.52,.02,.21,.32);
        }
      }
    }
  }
  const pads=[[-2.25,0],[2.25,0],[0,-2.5],[0,0]].map(([x,z],i)=>{
    const pad=box(scene,0x8194a4,x,.017,z,1.62,.025,1.62);
    box(scene,steel,x,.035,z,1.48,.02,1.48);
    sign(scene,["LEFT","RIGHT","FWD","BASE"][i],x,.055,z+.49,1.3,true);
    return pad;
  });
  const trail=box(scene,color,0,.075,0,.12,.04,1);
  const base=group(scene,0,0,0);
  const shadow=piece(base,new T.CircleGeometry(.78,32),0x192635,0,.08,0);
  shadow.rotation.x=-Math.PI/2;
  const bot=group(base,0,0,0);
  const wheels=[],arms=[];
  box(bot,steel,0,.44,0,1.03,.36,.97);
  box(bot,color,0,.65,0,1.08,.15,1.02);
  box(bot,steel,0,.85,0,.45,.4,.46);
  const torso=group(bot,0,1,0);
  box(torso,white,0,.2,0,.8,.65,.52);
  box(torso,color,0,.27,.27,.49,.16,.04);
  box(torso,steel,0,.6,0,.32,.21,.3);
  const head=group(torso,0,.89,0);
  box(head,white,0,0,0,.89,.55,.59);
  box(head,0x071725,0,0,.31,.79,.39,.08);
  const lamp=box(head,orange,0,.34,0,.29,.13,.2);
  for(const side of [-1,1]){
    box(head,color,side*.18,.02,.36,.11,.16,.025);
    const arm=group(torso,side*.55,.42,0);
    arms.push(arm);
    box(arm,color,0,0,0,.28,.28,.36);
    box(arm,white,0,-.27,0,.21,.43,.26);
    box(arm,steel,0,-.5,.09,.24,.22,.43);
    for(const z of [-.34,.34]){
      const hub=group(bot,side*.56,.36,z);
      wheels.push(hub);
      piece(hub,new T.CylinderGeometry(.29,.29,.22,20),0x101b28,0,0,0).rotation.z=Math.PI/2;
      for(let j=0;j<6;j++){
        const spoke=group(hub,0,0,0);
        spoke.rotation.x=j*Math.PI/3;
        box(spoke,color,side*.12,.115,0,.03,.19,.046);
        box(spoke,0x475765,0,.29,0,.21,.02,.055);
      }
    }
  }
  function move(action,t){
    const active=action!==undefined;
    const stop=action===3;
    const x=[-2.25,2.25,0,0][action]||0,z=action===2?-2.5:0;
    const smooth=v=>.5-.5*Math.cos(Math.PI*Math.max(0,Math.min(1,v)));
    const progress=smooth((t-.2)/.6);
    const turn=smooth(t*5)-smooth((t-.8)*5);
    bot.rotation.y=(x?Math.sign(x)*Math.PI/2:0)*turn;
    base.position.set(x*progress,0,z*progress);
    wheels.forEach(w=>w.rotation.x=progress*(z||Math.abs(x))/.29);
    torso.rotation.x=.08*Math.sin(t*Math.PI*4)*(1-t);
    head.rotation.y=active?Math.sign(x)*.45*Math.sin(t*Math.PI):0;
    arms.forEach((a,i)=>a.rotation.z=(i?1:-1)*(stop?1.45*smooth(4*t):.12+.52*Math.sin(t*Math.PI)));
    lamp.visible=stop;
    pads.forEach((pad,i)=>pad.material=newPad(i===action?(stop?orange:color):0x8194a4));
    trail.visible=active&&!stop&&progress>0;
    trail.scale.set(Math.abs(x)*progress+.12,.04,Math.abs(z)*progress+.12);
    trail.position.set(x*progress/2,.075,z*progress/2);
  }
  function newPad(value){return finishes.get(value)}
  move(undefined,0);
  return {scene,camera,move};
}
export const bays=["#63c9ff","#65efca","#c2a0ff"].map(build);
let view=0;
export function draw(){
  const w=canvas.clientWidth,h=canvas.clientHeight;
  if(canvas.width!==Math.floor(w*renderer.getPixelRatio())||canvas.height!==Math.floor(h*renderer.getPixelRatio()))renderer.setSize(w,h,false);
  bays.forEach(({scene,camera},i)=>{
    const width=w/3-4;
    camera.aspect=width/h;
    camera.position.set(...[[1.6,4.6,7.6],[0,10,.01],[4.7,2.9,6.4]][view]);
    camera.lookAt(0,view===1?0:.9,-.65);
    camera.zoom=Math.min(1,camera.aspect/1.17);
    camera.updateProjectionMatrix();
    renderer.setViewport(i*w/3+2,0,width,h);
    renderer.setScissor(i*w/3+2,0,width,h);
    renderer.render(scene,camera);
  });
}
document.getElementById("view").onclick=event=>{
  view=(view+1)%3;
  event.target.textContent=["Top view","Side view","Front view"][view];
  draw();
};
