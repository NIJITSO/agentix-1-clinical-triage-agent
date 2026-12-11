import React from 'react';
import { AlertOctagon, AlertTriangle, CheckCircle2, Clock, MinusCircle, ShieldAlert } from 'lucide-react';
import type { SafetyStatus, ValidationStatus } from '../../types';

export const SafetyStatusBadge: React.FC<{ status: SafetyStatus }> = ({ status }) => {
  if (status === 'urgent_human_assessment_required') {
    return (
      <span className="status-badge critical">
        <AlertOctagon size={12} aria-hidden="true" /> URGENT REVIEW REQUIRED
      </span>
    );
  }
  if (status === 'elevated_attention') {
    return (
      <span className="status-badge warning">
        <AlertTriangle size={12} aria-hidden="true" /> ELEVATED ATTENTION
      </span>
    );
  }
  return (
    <span className="status-badge success">
      <CheckCircle2 size={12} aria-hidden="true" /> ROUTINE
    </span>
  );
};

export const ValidationStatusBadge: React.FC<{ status: ValidationStatus }> = ({ status }) => {
  switch (status) {
    case 'approved':
      return (
        <span className="status-badge success">
          <CheckCircle2 size={12} aria-hidden="true" /> APPROVED
        </span>
      );
    case 'modified':
      return (
        <span className="status-badge info">
          <CheckCircle2 size={12} aria-hidden="true" /> MODIFIED
        </span>
      );
    case 'rejected':
      return (
        <span className="status-badge critical">
          <AlertOctagon size={12} aria-hidden="true" /> REJECTED
        </span>
      );
    case 'additional_info_requested':
      return (
        <span className="status-badge warning">
          <Clock size={12} aria-hidden="true" /> INFO REQUESTED
        </span>
      );
    default:
      return (
        <span className="status-badge warning">
          <Clock size={12} aria-hidden="true" /> PENDING VALIDATION
        </span>
      );
  }
};

export const ToolStatusBadge: React.FC<{ status: 'success' | 'failed' | 'skipped' }> = ({ status }) => {
  if (status === 'success') {
    return (
      <span className="status-badge success">
        <CheckCircle2 size={11} aria-hidden="true" /> SUCCESS
      </span>
    );
  }
  if (status === 'failed') {
    return (
      <span className="status-badge critical">
        <ShieldAlert size={11} aria-hidden="true" /> FAILED
      </span>
    );
  }
  return (
    <span className="status-badge">
      <MinusCircle size={11} aria-hidden="true" /> SKIPPED
    </span>
  );
};
