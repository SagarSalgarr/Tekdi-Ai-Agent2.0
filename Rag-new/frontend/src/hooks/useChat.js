import { useState, useCallback } from 'react';
import { api } from '../utils/api';

export const useChat = () => {
    const [messages, setMessages] = useState([]);
    const [isLoading, setIsLoading] = useState(false);
    const [sessionId] = useState(() => `session_${Date.now()}`);

    const sendMessage = useCallback(async (query) => {
        if (!query.trim()) return;

        // Add user message
        const userMessage = {
            id: Date.now(),
            role: 'user',
            content: query,
            timestamp: new Date()
        };

        setMessages(prev => [...prev, userMessage]);
        setIsLoading(true);

        try {
            const response = await api.chat(query, sessionId);

            // Add AI response
            const aiMessage = {
                id: Date.now() + 1,
                role: 'assistant',
                type: response.type,
                data: response.data,
                timestamp: new Date()
            };

            setMessages(prev => [...prev, aiMessage]);
        } catch (error) {
            console.error('Chat error:', error);

            // Add error message
            const errorMessage = {
                id: Date.now() + 1,
                role: 'assistant',
                type: 'error',
                data: { message: 'Sorry, something went wrong. Please try again.' },
                timestamp: new Date()
            };

            setMessages(prev => [...prev, errorMessage]);
        } finally {
            setIsLoading(false);
        }
    }, [sessionId]);

    const clearChat = useCallback(async () => {
        setMessages([]);
        try {
            await api.clearMemory(sessionId);
        } catch (error) {
            console.error('Clear memory error:', error);
        }
    }, [sessionId]);

    return {
        messages,
        isLoading,
        sendMessage,
        clearChat
    };
};
