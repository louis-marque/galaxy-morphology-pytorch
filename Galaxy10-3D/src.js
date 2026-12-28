import {icon} from './ui.js';
import * as T from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
import data from './data/graph.json';

const $=id=>document.getElementById(id);
const names=['Perturbée','Fusion','Lisse ronde','Lisse ovale','Lisse allongée','Spirale barrée','Bras serrés sans barre','Bras ouverts sans barre','Tranche sans bulbe','Tranche avec bulbe'];
const titles=['RVB','Bloc 1','Bloc 2','Bloc 3','Bloc 4','Vecteur','Sortie'];
const descriptions=['3 canaux de 96 × 96 pixels','16 cartes de 48 × 48','32 cartes de 24 × 24','64 cartes de 12 × 12','96 cartes de 6 × 6','96 × 3 × 3 valeurs après moyennage','10 scores après softmax'];
const scene=new T.Scene(), camera=new T.PerspectiveCamera(42,1,.05,160);
const canvas=document.querySelector('canvas');
const gl=canvas.getContext('webgl2',{alpha:true,antialias:true});
if(!gl){$('step').textContent='WebGL 2 indisponible. Active l’accélération graphique.';throw Error('WebGL2 required')}
const renderer=new T.WebGLRenderer({canvas,context:gl,alpha:true,antialias:true});
renderer.setPixelRatio(Math.min(1.75,devicePixelRatio));
camera.position.set(6,5,21);
const orbit=new OrbitControls(camera,canvas);
orbit.enableDamping=true;orbit.minDistance=1.5;orbit.maxDistance=65;
let time=0,playing=true,flight=false,chosen=5,home;
const clock={value:0},layers=data.layers,vec=(x,y,z)=>new T.Vector3(x,y,z);
const positions=layers.map((l,i)=>l.values[0].map((_,j)=>{
  const rows=[3,4,8,8,12,24,10][i],cols=l.values[0].length/rows;
  const scale=[.87,.66,.48,.51,.39,.2,.48][i];
  const z=(Math.floor(j/rows)-(cols-1)/2)*scale;
  return vec((i-3)*3.1+.235*z,((rows-1)/2-j%rows)*scale,.72*z);
}));
const tags=titles.map(t=>{const el=document.createElement('span');el.textContent=t;$('labels').append(el);return el});
function reset(){
  flight=false;orbit.enabled=true;orbit.target.set(0,0,0);
  camera.position.copy(home);orbit.update();$('flyLabel').textContent='Traverser';
}
function resize(){
  const {clientWidth:w,clientHeight:h}=$('scene');
  camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h,false);
  home=vec(-6,4,21).normalize().multiplyScalar(Math.max(16,30.5/camera.aspect));
  orbit.maxDistance=Math.max(65,home.length()*1.6);reset();
}
new ResizeObserver(resize).observe($('scene'));resize();

// Each link stores one dominant signed kernel coefficient or one dense weight.
const links=layers.slice(1).map((layer,i)=>{
  const list=[];
  positions[i+1].forEach((q,j)=>{
    if(!layer.weights) list.push({p:positions[i][Math.floor(j/9)],q,w:1});
    else layer.weights[j].forEach((w,k)=>list.push({p:positions[i][k],q,w}));
  });
  return list.sort((a,b)=>Math.abs(b.w)-Math.abs(a.w));
});
function geometry(attrs){
  const g=new T.BufferGeometry();
  for(const [name,[v,size]] of Object.entries(attrs))g.setAttribute(name,new T.Float32BufferAttribute(v,size));
  return g;
}
const common={transparent:true,depthWrite:false,blending:T.NormalBlending,uniforms:{time:clock}};
const lineMaterial=new T.ShaderMaterial({...common,vertexShader:`
  attribute vec3 info; varying vec3 v;
  void main(){v=info;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}
`,fragmentShader:`
  varying vec3 v;uniform float time;
  void main(){
    float d=time-v.x;
    float wave=exp(-d*d*105.);
    vec3 col=v.z>0.5?vec3(.49,.26,.88):(v.y>0.?vec3(.02,.42,.99):vec3(.89,.19,.46));
    float strength=abs(v.y);
    gl_FragColor=vec4(col,(.115+wave*.55)*strength);
  }`});
let lines;
function wire(){
  if(lines){scene.remove(lines);lines.geometry.dispose()}
  const xyz=[],info=[];let count=0;
  links.forEach((list,i)=>{
    const limit=i===4?list.length:Math.ceil(list.length*$('density').value/100);
    count+=limit;
    for(const {p,q,w} of list.slice(0,limit)){
      const weight=(i===4?.32:Math.sign(w)*Math.sqrt(Math.abs(w/list[0].w)));
      for(let j=0;j<12;j++)for(const t of [j/12,(j+1)/12]){
        const s=t*t*(3-2*t);
        xyz.push(p.x+(q.x-p.x)*t,p.y+(q.y-p.y)*s,p.z+(q.z-p.z)*s);
        info.push(i+t,weight,i===4?1:0);
      }
    }
  });
  lines=new T.LineSegments(geometry({position:[xyz,3],info:[info,3]}),lineMaterial);
  scene.add(lines);$('count').textContent=count.toLocaleString('fr-FR');
}
wire();$('density').onchange=wire;

const xyz=[],fields=[];
positions.forEach((nodes,i)=>nodes.forEach(p=>{xyz.push(...p.toArray());fields.push(i,0)}));
const points=new T.Points(geometry({position:[xyz,3],fields:[fields,2]}),new T.ShaderMaterial({...common,
  vertexShader:`
  attribute vec2 fields; varying float intensity;varying float pulse;varying float layer;uniform float time;
  void main(){
    layer=fields.x;intensity=fields.y;
    float d=time-layer;
    pulse=exp(-d*d*9.);
    if(layer==6. && d>0.)pulse=max(pulse,smoothstep(.15,.95,intensity));
    vec4 p=modelViewMatrix*vec4(position,1.);
    gl_Position=projectionMatrix*p;
    gl_PointSize=clamp((layer==5.?108.:360.)*(.76+intensity*.75+pulse*.54)/max(1.,-p.z),3.,110.);
  }`,fragmentShader:`
  varying float intensity;varying float pulse;varying float layer;
  void main(){
    float r=length(gl_PointCoord-.5)*2.;
    if(r>1.) discard;
    vec3 c=mix(vec3(.01,.43,.98),vec3(.45,.17,.85),layer/5.);
    if(layer==6.) c=vec3(.0,.56,.47);
    float core=1.-smoothstep(.19,.28,r);
    gl_FragColor=vec4(mix(c,vec3(.04,.09,.33),core*.28),min(1.,core*(.69+.31*intensity)+exp(-r*r*5.)*(.09+.18*intensity+.48*pulse)));
  }`}));
scene.add(points);
const pct=x=>(x*100).toFixed(1).replace('.',',')+' %';
function select(i){
  chosen=i;time=0;$('photo').src=data.images[i];$('actual').textContent=names[i];
  Array.from($('choices').children).forEach((btn,j)=>btn.classList.toggle('active',i===j));
  let index=0;
  const attr=points.geometry.attributes.fields;
  for(const layer of layers){
    const row=layer.values[i],max=Math.max(...row,1e-8);
    for(const value of row)attr.setY(index++,Math.sqrt(value/max));
  }
  attr.needsUpdate=true;
  $('gallery').close();
  updateScores();
}

function updateScores(){
  const i=chosen;
  const ranked=row=>row.map((v,k)=>[v,k]).sort((a,b)=>b[0]-a[0]);
  const ordered=ranked($('eight').ariaPressed==='true'?data.tta[i]:layers[6].values[i]);
  $('scores').innerHTML=ordered.slice(0,3).map(([v,k])=>
    '<div class="row">'+names[k]+'<b>'+pct(v)+'</b></div><div class="track"><div style="width:'+100*v+'%"></div></div>').join('');
  const ok=ordered[0][1]===i;
  $('verdict').textContent=ok?'✓  Classe de référence retrouvée':'Prédiction différente de la référence';
  $('verdict').classList.toggle('match',ok);
}
for(const id of ['one','eight'])$(id).onclick=()=>{
  for(const key of ['one','eight'])$(key).ariaPressed=String(key===id);
  updateScores();
};
data.images.forEach((url,i)=>{
  const btn=document.createElement('button'),im=new Image();
  im.src=url;im.alt=names[i];btn.title=names[i];btn.append(im,names[i]);btn.onclick=()=>select(i);$('choices').append(btn);
});
select(chosen);
function play(value){
 playing=value;
 $('play').innerHTML=icon(playing?'pause':'play');
 $('play').title=playing?'Pause':'Lecture';
 $('play').setAttribute('aria-label',$('play').title);
}
play(true);
$('play').onclick=()=>play(!playing);
$('reset').onclick=()=>{reset();time=0};
$('fly').onclick=()=>{
  if(flight)return reset();
  flight=true;orbit.enabled=false;time=0;play(true);$('flyLabel').textContent='Sortir';
};
$('time').oninput=e=>{play(false);time=e.target.value/100};
window.addEventListener('keydown',e=>{if(e.code==='Space'&&!document.querySelector('dialog[open]')&&!['INPUT','SELECT','BUTTON'].includes(e.target.tagName)){e.preventDefault();play(!playing)}});
let last=performance.now(),step=-1;
renderer.setAnimationLoop(now=>{
  const dt=Math.max(0,Math.min(.09,(now-last)/1000));last=now;
  if(playing)time+=dt*Number($('speed').value)*.8;
  if(time>=8&&playing){time=0;if(flight)reset()}
  if(flight){
    const x=-9.3+Math.min(time,6)*3.1;
    camera.position.set(x-4.1,1.1*Math.sin(time),2.3*Math.cos(.82*time));
    camera.lookAt(x+.75,0,0);
  }else orbit.update();
  clock.value=time;$('time').value=Math.round(time*100);
  $('time').style.setProperty('--progress',time*12.5+'%');
  $('counter').textContent=(time*1.25).toFixed(1).replace('.',',')+' s';
  const k=Math.min(6,Math.round(time));
  if(step!==k){step=k;$('number').textContent='Étape 0'+(k+1)+'   /   07';
    $('step').textContent=['Image d’entrée','Bloc convolutif 1','Bloc convolutif 2','Bloc convolutif 3','Bloc convolutif 4','Mise à plat','Classification'][k];$('explain').textContent=descriptions[k]}
  camera.updateMatrixWorld();
  tags.forEach((tag,j)=>{
    const p=vec((j-3)*3.1,2.95,0).project(camera);
    tag.hidden=flight||Math.abs(p.z)>1||p.y>.54||p.y<-.7||($('scene').clientWidth<620&&j!==k);
    tag.classList.toggle('hot',j===step);
    tag.style.left=(p.x+1)*50+'%';tag.style.top=(1-p.y)*50+'%';
  });
  renderer.render(scene,camera);
});
