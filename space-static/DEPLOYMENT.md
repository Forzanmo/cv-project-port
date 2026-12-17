# Free static deployment

The earlier Gradio and Gradio-Lite approaches are not needed. Static Spaces run HTML/JavaScript in the browser; Python training and ONNX export run in GitHub Actions. No Gradio browser Python or paid HF compute is required. GitHub Actions usage is subject to the repository's allowance.

1. Ensure the target is the **private** Static Space FORZAnmo/egypt-vision-lab-staging.
2. Create a fine-grained HF write token for that existing Space and configure the repository Actions secret HF_TOKEN. Never commit or paste the token.
3. After this change is merged, run **Deploy free private Static Space** from Actions on main. Do not run the old Gradio deployment.
4. Confirm the workflow succeeds and the Space loads. Test an image and verify that predictions and actual model evaluation metrics appear. Keep both repositories private unless separately approved.

The deployment uploads only explicit static assets, model weights, manifest and pinned ONNX Runtime Web. No datasets, Python runtime or token are included. The browser preview is an RGB-based simulation, not genuine sensor RAW. The classifier uses browser resizing rather than PIL resizing, so the exported numerical parity check covers model logits at the same preprocessed tensor, not pixel-level browser/PIL equivalence.
