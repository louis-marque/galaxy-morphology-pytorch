// The network runs in a worker. Batch normalization is folded into each convolution.
function engine() {
  let layers;
  function forward(input) {
    let a=input, n=96, c=3;
    for(const [w,b] of layers.slice(0,4)){
      const m=n/2, z=new Float32Array(b.length*m*m);
      for(let o=0;o<b.length;o++){
        const plane=new Float32Array(n*n).fill(b[o]);
        for(let i=0;i<c;i++) for(let dy=-1;dy<=1;dy++) for(let dx=-1;dx<=1;dx++){
          const v=w[(o*c+i)*9+(dy+1)*3+dx+1];
          const delta=i*n*n+dy*n+dx;
          for(let y=Math.max(0,-dy);y<n-Math.max(0,dy);y++){
            const end=y*n+n-Math.max(0,dx);
            for(let t=y*n+Math.max(0,-dx);t<end;t++) plane[t]+=a[t+delta]*v;
          }
        }
        for(let y=0;y<m;y++) for(let x=0;x<m;x++){
          const t=2*(y*n+x);
          z[(o*m+y)*m+x]=Math.max(0,plane[t],plane[t+1],plane[t+n],plane[t+n+1]);
        }
      }
      a=z;n=m;c=b.length;
    }
    const [w,b]=layers[4], logits=Array.from(b);
    for(let i=0;i<864;i++){
      const t=Math.floor(i/9)*36+Math.floor(i%9/3)*12+2*(i%3);
      const v=(a[t]+a[t+1]+a[t+6]+a[t+7])/4;
      for(let j=0;j<10;j++) logits[j]+=w[j*864+i]*v;
    }
    const ex=logits.map(x=>Math.exp(x-Math.max(...logits))), total=ex.reduce((a,b)=>a+b);
    return ex.map(x=>x/total);
  }
  onmessage=({data:{weights,pixels,views,id}})=>{
    if(weights) layers=weights;
    const mean=Array(10).fill(0);
    for(let k=0;k<views;k++){
      const input=new Float32Array(3*96*96);
      for(let y=0;y<96;y++) for(let x=0;x<96;x++){
        let u=x,v=y;
        for(let j=0;j<k%4;j++) [u,v]=[95-v,u];
        if(k>=4) u=95-u;
        for(let c=0;c<3;c++) input[c*9216+y*96+x]=pixels[4*(96*v+u)+c]/255;
      }
      forward(input).forEach((p,j)=>mean[j]+=p/views);
    }
    postMessage({id,mean});
  };
}
const worker=new Worker(URL.createObjectURL(new Blob(['('+engine.toString()+')()'],{type:'text/javascript'})));
const byId=id=>document.getElementById(id);
const decode=s=>new Float32Array(Uint8Array.from(atob(s),x=>x.charCodeAt(0)).buffer);
let weights=payload.weights.map(pair=>pair.map(decode)),serial=0;
const ctx=byId('sky').getContext('2d');
function classify(){
  byId('status').textContent='Calcul en cours…';
  worker.postMessage({weights,pixels:ctx.getImageData(0,0,96,96).data,views:byId('tta').checked?8:1,id:++serial});
  weights=null;
}
worker.onmessage=({data:{id,mean}})=>{
  if(id!==serial)return;
  const ranking=mean.map((v,i)=>[v,i]).sort((a,b)=>b[0]-a[0]);
  byId('status').textContent=payload.names[ranking[0][1]];
  byId('scores').innerHTML=ranking.slice(0,4).map(([v,i])=>
    '<p>'+payload.names[i]+'<strong>'+(100*v).toFixed(1)+' %</strong></p><div class="track"><div style="width:'+100*v+'%"></div></div>').join('');
  byId('scores').dataset.values=JSON.stringify(mean);
};
function show(image,label){
  const n=Math.min(image.width,image.height);
  ctx.drawImage(image,(image.width-n)/2,(image.height-n)/2,n,n,0,0,96,96);
  byId('label').textContent=label;
  classify();
}
payload.examples.forEach((url,i)=>{
  const image=new Image(),button=document.createElement('button');
  image.alt=payload.names[i];button.title=image.alt;
  button.onclick=()=>show(image,'Annotation · '+image.alt);
  if(i===5)image.onload=button.onclick;
  image.src=url;button.append(image);byId('samples').append(button);
});
byId('tta').onchange=classify;
byId('upload').onchange=async e=>{
  const file=e.target.files[0];if(!file)return;
  try{const img=await createImageBitmap(file);show(img,'Image personnelle · recadrage centré');img.close()}
  catch{byId('label').textContent='Image illisible. Choisis un fichier PNG ou JPEG.'}
};
