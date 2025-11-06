import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import sys

# Configuration
MODEL_PATH = "./my_gpt2_model"  # Path to your saved model
MAX_LENGTH = 512
TEMPERATURE = 0.8  # Higher = more creative, Lower = more focused
TOP_P = 0.9  # Nucleus sampling parameter
TOP_K = 50  # Top-k sampling parameter

class OfflineChatbot:
    def __init__(self, model_path):
        """Initialize the chatbot with your trained model"""
        print("Loading model... This may take a few seconds.")
        
        # Check for GPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load model and tokenizer
        try:
            self.tokenizer = GPT2Tokenizer.from_pretrained(model_path)
            self.model = GPT2LMHeadModel.from_pretrained(model_path).to(self.device)
            self.model.eval()  # Set to evaluation mode
            print("✓ Model loaded successfully!\n")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Make sure you've trained and saved the model first!")
            sys.exit(1)
        
        # Conversation history
        self.conversation_history = []
    
    def generate_response(self, user_input, use_history=True):
        """Generate a response to user input"""
        
        # Build prompt with conversation history
        if use_history and self.conversation_history:
            prompt = ""
            for user_msg, bot_msg in self.conversation_history[-3:]:  # Last 3 exchanges
                prompt += f"User: {user_msg}\nBot: {bot_msg}\n"
            prompt += f"User: {user_input}\nBot:"
        else:
            prompt = f"User: {user_input}\nBot:"
        
        # Tokenize input
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        # Generate response
        with torch.no_grad():
            output = self.model.generate(
                input_ids,
                max_length=input_ids.shape[1] + 150,  # Add tokens to prompt
                temperature=TEMPERATURE,
                top_p=TOP_P,
                top_k=TOP_K,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                num_return_sequences=1,
                repetition_penalty=1.2,  # Reduce repetition
                no_repeat_ngram_size=3
            )
        
        # Decode response
        full_response = self.tokenizer.decode(output[0], skip_special_tokens=True)
        
        # Extract only the bot's response
        bot_response = full_response.split("Bot:")[-1].strip()
        
        # Clean up response (stop at next "User:" if present)
        if "User:" in bot_response:
            bot_response = bot_response.split("User:")[0].strip()
        
        # Add to conversation history
        self.conversation_history.append((user_input, bot_response))
        
        return bot_response
    
    def chat(self):
        """Start interactive chat session"""
        print("=" * 60)
        print("OFFLINE GPT-2 CHATBOT")
        print("=" * 60)
        print("Commands:")
        print("  - Type 'quit' or 'exit' to end the conversation")
        print("  - Type 'clear' to reset conversation history")
        print("  - Type 'settings' to adjust generation parameters")
        print("=" * 60)
        print()
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("\nBot: Goodbye! Have a great day!")
                    break
                
                elif user_input.lower() == 'clear':
                    self.conversation_history = []
                    print("\nConversation history cleared.\n")
                    continue
                
                elif user_input.lower() == 'settings':
                    self.adjust_settings()
                    continue
                
                # Generate and print response
                print("\nBot: ", end="", flush=True)
                response = self.generate_response(user_input)
                print(response)
                print()
                
            except KeyboardInterrupt:
                print("\n\nBot: Goodbye!")
                break
            except Exception as e:
                print(f"\nError generating response: {e}")
                print("Please try again.\n")
    
    def adjust_settings(self):
        """Adjust generation parameters"""
        global TEMPERATURE, TOP_P, TOP_K
        
        print("\nCurrent Settings:")
        print(f"  Temperature: {TEMPERATURE} (0.1-2.0, higher=more creative)")
        print(f"  Top-p: {TOP_P} (0.1-1.0, nucleus sampling)")
        print(f"  Top-k: {TOP_K} (1-100, limits vocabulary)")
        print("\nPress Enter to keep current value.")
        
        try:
            temp = input("\nNew temperature: ").strip()
            if temp:
                TEMPERATURE = float(temp)
            
            top_p = input("New top-p: ").strip()
            if top_p:
                TOP_P = float(top_p)
            
            top_k = input("New top-k: ").strip()
            if top_k:
                TOP_K = int(top_k)
            
            print("\n✓ Settings updated!\n")
        except ValueError:
            print("\nInvalid input. Settings unchanged.\n")

def main():
    """Main function to run the chatbot"""
    chatbot = OfflineChatbot(MODEL_PATH)
    chatbot.chat()

if __name__ == "__main__":
    main()

"""
USAGE:
1. Make sure you've trained and saved your model first (using train_gpt2.py)
2. Run this script: python chat_gpt2.py
3. Start chatting!

TIPS:
- Adjust TEMPERATURE for creativity (0.7-0.9 recommended)
- Lower temperature (0.3-0.5) for more focused/deterministic responses
- Higher temperature (1.0-1.5) for more creative/random responses
- The model keeps last 3 conversation exchanges for context

LIMITATIONS:
- GPT-2 is not as capable as ChatGPT (which uses GPT-3.5/4)
- May produce less coherent long responses
- Limited instruction-following ability
- No safety filtering built-in
"""