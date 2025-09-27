import os
import argparse
from promptda.promptda import PromptDA
from promptda.utils.io_wrapper import load_image, load_depth, save_depth
from promptda.utils.logger import Log

def main():
    parser = argparse.ArgumentParser(description='PromptDA Inference')
    parser.add_argument('--image_path', type=str, default="assets/example_images/image.jpg",
                        help='Path to input image')
    parser.add_argument('--prompt_depth_path', type=str, default="assets/example_images/arkit_depth.png",
                        help='Path to prompt depth image')
    parser.add_argument('--output_path', type=str, default="results/output_depth.png",
                        help='Path to save output depth')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Local model checkpoint path')
    parser.add_argument('--encoder', type=str, default='vitl', choices=['vits', 'vitb', 'vitl'],
                        help='Encoder type')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    parser.add_argument('--use_online', action='store_true',
                        help='Use online model from Hugging Face')
    
    args = parser.parse_args()
    
    # 检查输入文件是否存在
    if not os.path.exists(args.image_path):
        Log.error(f"Image file not found: {args.image_path}")
        return
    
    if not os.path.exists(args.prompt_depth_path):
        Log.error(f"Prompt depth file not found: {args.prompt_depth_path}")
        return
    
    # 加载输入数据
    Log.info(f"Loading image from: {args.image_path}")
    image = load_image(args.image_path).to(args.device)
    
    Log.info(f"Loading prompt depth from: {args.prompt_depth_path}")
    prompt_depth = load_depth(args.prompt_depth_path).to(args.device)
    
    # 加载模型
    try:
        if args.use_online:
            Log.info("Loading model from Hugging Face...")
            model = PromptDA.from_pretrained(f"depth-anything/prompt-depth-anything-{args.encoder}").to(args.device).eval()
        elif args.model_path and os.path.exists(args.model_path):
            Log.info(f"Loading model from local path: {args.model_path}")
            model = PromptDA(encoder=args.encoder, ckpt_path=args.model_path).to(args.device).eval()
        else:
            # 尝试默认路径
            default_paths = [
                f'checkpoints/promptda_{args.encoder}.ckpt',
                f'checkpoints/prompt-depth-anything-{args.encoder}.ckpt',
                f'model_{args.encoder}.ckpt'
            ]
            
            model_loaded = False
            for path in default_paths:
                if os.path.exists(path):
                    Log.info(f"Loading model from: {path}")
                    model = PromptDA(encoder=args.encoder, ckpt_path=path).to(args.device).eval()
                    model_loaded = True
                    break
            
            if not model_loaded:
                Log.error("No valid model found. Please specify --model_path or use --use_online")
                Log.info("Tried paths:")
                for path in default_paths:
                    Log.info(f"  - {path}")
                return
                
    except Exception as e:
        Log.error(f"Failed to load model: {e}")
        return
    
    # 推理
    Log.info("Running inference...")
    try:
        depth = model.predict(image, prompt_depth)
        Log.info(f"Inference completed. Output shape: {depth.shape}")
        
        # 保存结果
        Log.info(f"Saving results to: {args.output_path}")
        save_depth(depth, prompt_depth=prompt_depth, image=image, output_path=args.output_path)
        Log.info("Inference completed successfully!")
        
    except Exception as e:
        Log.error(f"Inference failed: {e}")
        return

if __name__ == "__main__":
    main()