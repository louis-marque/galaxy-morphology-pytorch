const paths={
  sliders:'M3 7h5m4 0h9M3 17h10m4 0h4M8 4h4v6H8zM13 14h4v6h-4z',
  help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 2.8q-1 .4-1 2M12 17v.2',
  expand:'M9 4H4v5m11-5h5v5M4 15v5h5m6 0h5v-5',
  close:'M6 6l12 12M6 18 18 6',
  grid:'M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z',
  fly:'M3 11 21 3l-8 18-2-8zM11 13 21 3',
  reset:'M4 10a8 8 0 1 1 1 7M4 4v6h6',
  play:'M7 4 20 12 7 20z',pause:'M6 5h4v14H6zM14 5h4v14h-4z'
};
export const icon=k=>'<svg aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.7" fill="'+(['pause','play'].includes(k)?'currentColor':'none')+'" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[k]+'"/></svg>';
const $=id=>document.getElementById(id);
document.querySelectorAll('[data-icon]').forEach(b=>b.insertAdjacentHTML('afterbegin',icon(b.dataset.icon)));
for(const [id,panel] of [['picker','gallery'],['settings','options'],['help','guide']]){
  $(id).onclick=()=>$(panel).showModal();
  $(panel).querySelector('.close').onclick=()=>$(panel).close();
  $(panel).onclick=e=>{if(e.target===$(panel)&&!e.target.matches(':hover'))$(panel).close()};
}
$('focus').onclick=()=>document.body.classList.add('focus');
$('restore').onclick=()=>document.body.classList.remove('focus');
window.addEventListener('keydown',e=>{if(e.key==='Escape'&&!document.querySelector('dialog[open]'))$('restore').click()});
$('showlabels').onchange=e=>$('labels').hidden=!e.target.checked;
