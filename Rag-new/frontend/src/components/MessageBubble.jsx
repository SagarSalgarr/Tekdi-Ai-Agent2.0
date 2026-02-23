import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { motion } from 'framer-motion';
import { Bot, User, Lightbulb, AlertCircle, CheckCircle } from 'lucide-react';
import './MessageBubble.css';

const MessageBubble = ({ message }) => {
    const isUser = message.role === 'user';
    const { type, data } = message;

    // User message
    if (isUser) {
        return (
            <motion.div
                className="message-container user"
                initial={{ opacity: 0, x: 20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ duration: 0.3 }}
            >
                <div className="message-bubble user-bubble glass">
                    <div className="message-icon">
                        <User size={20} />
                    </div>
                    <div className="message-content">
                        {message.content}
                    </div>
                </div>
            </motion.div>
        );
    }

    // AI message - different types
    return (
        <motion.div
            className="message-container assistant"
            initial={{ opacity: 0, x: -20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.3 }}
        >
            <div className={`message-bubble ai-bubble glass ${type}`}>
                <div className="message-icon glow">
                    <Bot size={20} />
                </div>
                <div className="message-content">
                    {type === 'answer' && <AnswerMessage data={data} />}
                    {type === 'clarification_needed' && <ClarificationMessage data={data} />}
                    {type === 'no_answer' && <NoAnswerMessage data={data} />}
                    {type === 'error' && <ErrorMessage data={data} />}
                </div>
            </div>
        </motion.div>
    );
};

const AnswerMessage = ({ data }) => (
    <div className="answer-message">
        <div className="answer-text">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {data.answer}
            </ReactMarkdown>
        </div>

        {data.sources && data.sources.length > 0 && (
            <div className="sources">
                <div className="sources-header">
                    <Lightbulb size={16} />
                    <span>Sources</span>
                </div>
                {data.sources.map((source, idx) => (
                    <div key={idx} className="source-card glass">
                        <div className="source-meta">
                            <span className="source-name">{source.source}</span>
                            <span className="source-score">
                                {(source.score * 100).toFixed(0)}% match
                            </span>
                        </div>
                        <div className="source-text">{source.text}</div>
                    </div>
                ))}
            </div>
        )}

        {data.confidence && (
            <div className="confidence-indicator">
                <div className="confidence-bar">
                    <motion.div
                        className="confidence-fill"
                        initial={{ width: 0 }}
                        animate={{ width: `${data.confidence * 100}%` }}
                        transition={{ duration: 0.5, delay: 0.2 }}
                        style={{
                            background: data.confidence > 0.7
                                ? 'var(--color-success)'
                                : data.confidence > 0.5
                                    ? 'var(--color-warning)'
                                    : 'var(--color-error)'
                        }}
                    />
                </div>
                <span className="confidence-label">
                    {(data.confidence * 100).toFixed(0)}% confidence
                </span>
            </div>
        )}
    </div>
);

const ClarificationMessage = ({ data }) => (
    <div className="clarification-message">
        <div className="clarification-header">
            <AlertCircle size={20} className="animate-pulse" />
            <span>I need some clarification to help you better:</span>
        </div>

        <div className="clarification-questions">
            {data.questions?.map((q, idx) => (
                <motion.div
                    key={idx}
                    className="clarification-question glass"
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: idx * 0.1 }}
                >
                    <div className="question-number">{idx + 1}</div>
                    <div className="question-content">
                        <div className="question-text">{q.question}</div>
                        <div className="question-reason">{q.reason}</div>
                    </div>
                </motion.div>
            ))}
        </div>

        <div className="clarification-footer">
            Feel free to answer any of these questions, and I'll provide a more accurate response.
        </div>
    </div>
);

const NoAnswerMessage = ({ data }) => (
    <div className="no-answer-message">
        <AlertCircle size={20} />
        <p>{data.message}</p>
    </div>
);

const ErrorMessage = ({ data }) => (
    <div className="error-message">
        <AlertCircle size={20} />
        <p>{data.message}</p>
    </div>
);

export default MessageBubble;
