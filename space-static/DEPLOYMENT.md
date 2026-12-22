# Free static deployment

The earlier Gradio and Gradio-Lite approaches are not needed. Static Spaces run HTML/JavaScript in the browser; Python training and ONNX export run in GitHub Actions. No Gradio browser Python or paid HF compute is required. GitHub Actions usage is subject to the repository's allowance.

1. Ensure the target is the **private** Static Space FORZAnmo/egypt-vision-lab-staging.
2. Create a fine-grained HF write token for that existing Space and configure the repository Actions secret HF_TOKEN. Never commit or paste the token.
3. After this change is merged, run **Deploy free private Static Space** from Actions on main. Do not run the old Gradio deployment.
4. Confirm the workflow succeeds and the Space loads. Test an image and verify that predictions and actual model evaluation metrics appear. Keep both repositories private unless separately approved.

The deployment uploads only explicit static assets, model weights, manifest and pinned ONNX Runtime Web. No datasets, Python runtime or token are included. The browser preview is an RGB-based simulation, not genuine sensor RAW. The classifier uses browser resizing rather than PIL resizing, so the exported numerical parity check covers model logits at the same preprocessed tensor, not pixel-level browser/PIL equivalence.

# Vercel (static, no server)

Live at **https://static-publish.vercel.app** (production, public), deployed from branch `readme-submission-fixes`
on 21 December 2026 and redeployed from `finalization` on 22 December 2026. The site is plain files, so Vercel needs no
build step and no secrets. `vercel.json` in this folder sets the `.onnx` and `.wasm` content types and cache headers,
and is copied into the built site.

Run these from the repository root:

```bash
npm i -g vercel                      # once
vercel login                         # once, finish in the browser
npm install --prefix outputs/static-runtime --ignore-scripts --no-audit --no-fund onnxruntime-web@1.22.0
python space/flower_demo.py --out outputs/flower-demo     # needs data/flowers102 (already local)
python space/export_flower_onnx.py                         # writes outputs/static-publish/model/
python scripts/build_static_site.py                        # pages, card data, thumbnails, model, runtime
cd outputs/static-publish
vercel deploy                        # preview URL: open it, classify an image, check the console
                                     # (a new project's first deploy goes straight to production)
vercel deploy --prod                 # production URL
```

On the first `vercel deploy`, accept the defaults: a new project, no framework, no build command, and `.` as the
output directory. The built folder holds no data, no token and no `.vercel/` link file, because `.vercel/` is
git-ignored.

**Who can open the URL.** Vercel's default Deployment Protection (Standard Protection on the Hobby plan) puts preview
URLs behind a Vercel login, while the production domain stays public. To change it: Project → Settings → Deployment
Protection → Vercel Authentication. It was left at the default: the production URL above is public, while each deployment's own
`*.vercel.app` URL redirects to a Vercel login.
