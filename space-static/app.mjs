import {processISP,softmax} from "./isp.mjs";
const $=id=>document.getElementById(id),canvas=$("original"),ctx=canvas.getContext("2d",{willReadFrequently:true});
let original=null,bitmap=null,session=null,manifest=null,generation=0;
function display(id,data,w,h){const c=$(id);c.width=w;c.height=h;c.getContext("2d").putImageData(new ImageData(data,w,h),0,0);}
function render(){if(!original)return;const {data,width:w,height:h}=original;const r=processISP(data,w,h,+$("red").value,+$("blue").value,+$("gamma").value);display("bayer",r.mosaic,w,h);display("demosaic",r.rgb,w,h);display("corrected",r.out,w,h);}
for(const id of ["red","blue","gamma"])$(id).addEventListener("input",render);
$("upload").addEventListener("change",async e=>{const file=e.target.files[0];if(!file)return;const version=++generation;$("classify").disabled=true;$("predictions").replaceChildren();original=null;bitmap?.close();bitmap=null;try{
 if(!["image/jpeg","image/png","image/webp"].includes(file.type)||file.size>20*1024*1024)throw Error("Choose a supported image under 20 MB.");
 const next=await createImageBitmap(file);if(version!==generation){next.close();return;}if(next.width<2||next.height<2||next.width*next.height>24000000){next.close();throw Error("Choose an image between 2×2 and 24 megapixels.");}bitmap=next;
 const scale=Math.min(1,640/Math.max(bitmap.width,bitmap.height));canvas.width=Math.max(2,Math.round(bitmap.width*scale));canvas.height=Math.max(2,Math.round(bitmap.height*scale));ctx.drawImage(bitmap,0,0,canvas.width,canvas.height);original=ctx.getImageData(0,0,canvas.width,canvas.height);render();$("status").textContent="Image ready. Adjust the controls or run classification.";$("classify").disabled=false;
 }catch(err){if(version===generation){$("status").textContent=err.message;}}
});
$("classify").addEventListener("click",async()=>{if(!bitmap)return;const version=generation;$("classify").disabled=true;$("prediction-status").textContent="Loading / running model…";$("predictions").replaceChildren();try{
 if(!globalThis.ort)throw Error("The published inference runtime is missing.");
 if(!manifest){const res=await fetch("./model/flower_manifest.json");if(!res.ok)throw Error("Model manifest unavailable.");manifest=await res.json();}
 if(!session){ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL("./runtime/",location.href).href;session=await ort.InferenceSession.create("./model/flower.onnx",{executionProviders:["wasm"]});}
 if(version!==generation||!bitmap)return;
 const c=document.createElement("canvas");c.width=c.height=128;const g=c.getContext("2d");g.drawImage(bitmap,0,0,128,128);const pixels=g.getImageData(0,0,128,128).data,n=128*128,input=new Float32Array(3*n),mean=[.485,.456,.406],std=[.229,.224,.225];
 for(let ch=0;ch<3;ch++)for(let i=0;i<n;i++)input[ch*n+i]=(pixels[i*4+ch]/255-mean[ch])/std[ch];
 const result=await session.run({image:new ort.Tensor("float32",input,[1,3,128,128])});if(version!==generation)return;
 const p=softmax(result.logits.data);if(p.length!==manifest.labels.length)throw Error("Model label mismatch.");
 p.map((score,i)=>({score,label:manifest.labels[i]})).sort((a,b)=>b.score-a.score).slice(0,5).forEach(({score,label})=>{const li=document.createElement("li");li.textContent=label+" — "+(score*100).toFixed(1)+"%";$("predictions").append(li);});
 $("prediction-status").textContent="Inference complete (browser CPU).";$("metrics").textContent="Official validation split: "+manifest.n_validation+" images; accuracy "+(100*manifest.validation_accuracy).toFixed(1)+"%.";
 }catch(err){if(version===generation)$("prediction-status").textContent="Inference failed: "+err.message;}finally{if(version===generation)$("classify").disabled=!bitmap;}
});
