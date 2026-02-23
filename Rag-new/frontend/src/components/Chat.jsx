import React, { useState, useRef, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Send, Loader2, Sparkles } from 'lucide-react';
import { useChat } from '../hooks/useChat';
import MessageBubble from './MessageBubble';
import './Chat.css';

const Chat = () => {
    const { messages, isLoading, sendMessage } = useChat();
    const [input, setInput] = useState('');
    const messagesEndRef = useRef(null);
    const inputRef = useRef(null);

    const scrollToBottom = () => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    };

    useEffect(() => {
        scrollToBottom();
    }, [messages]);

    const handleSubmit = (e) => {
        e.preventDefault();
        if (input.trim() && !isLoading) {
            sendMessage(input);
            setInput('');
            inputRef.current?.focus();
        }
    };

    const handleKeyPress = (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSubmit(e);
        }
    };

    return (
        <div className="chat-container">
            {/* Header */}
            <motion.div
                className="chat-header glass"
                initial={{ y: -20, opacity: 0 }}
                animate={{ y: 0, opacity: 1 }}
            >
                <div className="header-content">
                    <div className="header-icon animate-glow">
                        <Sparkles size={24} />
                    </div>
                    <div className="header-text">
                        <h1 className="gradient-text">Intelligent RAG Assistant</h1>
                        <p>Ask me anything - I'll think deeply and ask clarifying questions if needed</p>
                    </div>
                </div>
            </motion.div>

            {/* Messages Area */}
            <div className="messages-area">
                <AnimatePresence mode="popLayout">
                    {messages.length === 0 && (
                        <motion.div
                            className="empty-state"
                            initial={{ opacity: 0, scale: 0.9 }}
                            animate={{ opacity: 1, scale: 1 }}
                            exit={{ opacity: 0, scale: 0.9 }}
                        >
                            <div className="empty-icon animate-glow">
                                <Sparkles size={48} />
                            </div>
                            <h2 className="gradient-text">Welcome to the Future of AI</h2>
                            <p>I'm not just a chatbot - I'm an intelligent agent that:</p>
                            <ul className="features-list">
                                <li>🧠 Thinks deeply before answering</li>
                                <li>❓ Asks clarifying questions when needed</li>
                                <li>✨ Verifies my own answers for accuracy</li>
                                <li>📚 Cites sources for transparency</li>
                                <li>💭 Maintains context across conversations</li>
                            </ul>
                            <p className="cta-text">Ask me something to get started!</p>
                        </motion.div>
                    )}

                    {messages.map((message) => (
                        <MessageBubble key={message.id} message={message} />
                    ))}
                </AnimatePresence>

                {isLoading && (
                    <motion.div
                        className="typing-indicator"
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                    >
                        <div className="typing-bubble glass">
                            <Loader2 className="animate-spin" size={20} />
                            <span>Analyzing context...</span>
                        </div>
                    </motion.div>
                )}

                <div ref={messagesEndRef} />
            </div>

            {/* Input Area */}
            <motion.div
                className="input-area glass"
                initial={{ y: 20, opacity: 0 }}
                animate={{ y: 0, opacity: 1 }}
            >
                <form onSubmit={handleSubmit} className="input-form">
                    <textarea
                        ref={inputRef}
                        value={input}
                        onChange={(e) => setInput(e.target.value)}
                        onKeyPress={handleKeyPress}
                        placeholder="Ask me anything... (Shift + Enter for new line)"
                        className="input-field"
                        rows="1"
                        disabled={isLoading}
                    />
                    <button
                        type="submit"
                        className="send-button"
                        disabled={!input.trim() || isLoading}
                    >
                        {isLoading ? (
                            <Loader2 className="animate-spin" size={20} />
                        ) : (
                            <Send size={20} />
                        )}
                    </button>
                </form>
            </motion.div>
        </div>
    );
};

export default Chat;
