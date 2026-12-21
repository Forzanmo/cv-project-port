export const channelAt=(x,y)=>y%2===0?(x%2===0?0:1):(x%2===0?1:2);
const clamp=v=>Math.max(0,Math.min(255,v));
export function processISP(rgba,w,h,red=1,blue=1,gamma=1){
 if(w<2||h<2||rgba.length!==w*h*4||![red,blue,gamma].every(v=>Number.isFinite(v)&&v>0))throw Error("Invalid image or gains");
 const mosaic=new Uint8ClampedArray(w*h*4),rgb=new Uint8ClampedArray(w*h*4),out=new Uint8ClampedArray(w*h*4);
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=4*(y*w+x),c=channelAt(x,y);mosaic[i+c]=rgba[i+c];mosaic[i+3]=255;}
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=4*(y*w+x),own=channelAt(x,y);
  for(let c=0;c<3;c++){let sum=0,n=0;
   if(c===own){sum=mosaic[i+c];n=1;}else for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){const a=x+dx,b=y+dy;if(a>=0&&a<w&&b>=0&&b<h&&channelAt(a,b)===c){sum+=mosaic[4*(b*w+a)+c];n++;}}
   rgb[i+c]=n?sum/n:0;const gain=c===0?red:c===2?blue:1;out[i+c]=255*Math.pow(clamp(rgb[i+c]*gain)/255,1/gamma);
  }rgb[i+3]=out[i+3]=255;
 }
 return {mosaic,rgb,out};
}
export function softmax(logits){if(!logits.length||!Array.from(logits).every(Number.isFinite))throw Error("Invalid logits");const m=Math.max(...logits),p=Array.from(logits,x=>Math.exp(x-m)),sum=p.reduce((a,b)=>a+b,0);return p.map(x=>x/sum);}
