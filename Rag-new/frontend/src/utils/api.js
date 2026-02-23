import axios from 'axios';

const API_BASE = '/api';

export const api = {
    // Chat endpoint
    chat: async (query, sessionId = 'default') => {
        const response = await axios.post(`${API_BASE}/chat`, {
            query,
            session_id: sessionId
        });
        return response.data;
    },

    // Ingest document
    ingestText: async (text, metadata = {}) => {
        const response = await axios.post(`${API_BASE}/ingest`, {
            text,
            metadata
        });
        return response.data;
    },

    // Upload file
    ingestFile: async (file) => {
        const formData = new FormData();
        formData.append('file', file);

        const response = await axios.post(`${API_BASE}/ingest/file`, formData, {
            headers: {
                'Content-Type': 'multipart/form-data'
            }
        });
        return response.data;
    },

    // Health check
    healthCheck: async () => {
        const response = await axios.get(`${API_BASE}/health`);
        return response.data;
    },

    // Get stats
    getStats: async () => {
        const response = await axios.get(`${API_BASE}/stats`);
        return response.data;
    },

    // Clear memory
    clearMemory: async (sessionId) => {
        const response = await axios.post(`${API_BASE}/memory/clear/${sessionId}`);
        return response.data;
    }
};
