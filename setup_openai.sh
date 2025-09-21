#!/bin/bash

echo "🔑 OpenAI API Key Setup"
echo "======================"

# Check if API key is already set
if [ ! -z "$OPENAI_API_KEY" ]; then
    echo "✅ OpenAI API key is already set!"
    echo "Key: ${OPENAI_API_KEY:0:10}..."
    exit 0
fi

echo "Please follow these steps:"
echo ""
echo "1. 🌐 Go to: https://platform.openai.com/api-keys"
echo "2. 🔐 Log in or create an account"
echo "3. 💳 Add payment method at: https://platform.openai.com/account/billing"
echo "4. 🔑 Create a new API key"
echo "5. 📋 Copy the key (starts with 'sk-')"
echo ""
echo "Then run:"
echo "export OPENAI_API_KEY='your-key-here'"
echo ""
echo "To make it permanent:"
echo "echo 'export OPENAI_API_KEY=\"your-key-here\"' >> ~/.zshrc"
echo "source ~/.zshrc"
echo ""
echo "💡 Tip: Start with $5-10 in credits for testing"
