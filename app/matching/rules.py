"""
Rule-based validation system for legal and compliance clauses.
"""
import logging
import re
from typing import List, Dict, Any, Optional, Set
from dataclasses import dataclass
from enum import Enum

from app.models import RankedClause, ValidatedClause, QueryContext

logger = logging.getLogger(__name__)


class RuleType(str, Enum):
    """Types of validation rules."""
    CONSISTENCY = "consistency"
    COMPLETENESS = "completeness"
    LEGAL_COMPLIANCE = "legal_compliance"
    CONTEXT_RELEVANCE = "context_relevance"


@dataclass
class ValidationRule:
    """Represents a validation rule."""
    id: str
    name: str
    rule_type: RuleType
    description: str
    pattern: Optional[str] = None
    keywords: Optional[List[str]] = None
    weight: float = 1.0
    enabled: bool = True


@dataclass
class RuleResult:
    """Result of applying a validation rule."""
    rule_id: str
    passed: bool
    confidence: float
    message: str
    details: Optional[Dict[str, Any]] = None


@dataclass
class RuleValidationResult:
    """Result of rule validation for a clause."""
    clause_id: str
    rule_results: List[RuleResult]
    overall_score: float
    passed_rules: List[str]
    failed_rules: List[str]


class RuleEngine:
    """Rule engine for clause validation."""
    
    def __init__(self):
        """Initialize the rule engine with predefined rules."""
        self.rules = self._initialize_rules()
        self.rule_cache = {}
    
    def _initialize_rules(self) -> Dict[str, ValidationRule]:
        """Initialize predefined validation rules."""
        rules = {}
        
        # Legal compliance rules
        rules["legal_coverage_consistency"] = ValidationRule(
            id="legal_coverage_consistency",
            name="Coverage Consistency Check",
            rule_type=RuleType.LEGAL_COMPLIANCE,
            description="Ensures coverage clauses are consistent with policy terms",
            keywords=["coverage", "covered", "includes", "excludes", "policy"],
            weight=1.0
        )
        
        rules["exclusion_clarity"] = ValidationRule(
            id="exclusion_clarity",
            name="Exclusion Clarity Check",
            rule_type=RuleType.LEGAL_COMPLIANCE,
            description="Validates that exclusions are clearly stated",
            keywords=["exclude", "excluded", "not covered", "limitation", "restriction"],
            weight=0.9
        )
        
        rules["condition_completeness"] = ValidationRule(
            id="condition_completeness",
            name="Condition Completeness Check",
            rule_type=RuleType.COMPLETENESS,
            description="Ensures all conditions and requirements are specified",
            keywords=["condition", "requirement", "must", "shall", "provided that"],
            weight=0.8
        )
        
        # Context relevance rules
        rules["query_relevance"] = ValidationRule(
            id="query_relevance",
            name="Query Relevance Check",
            rule_type=RuleType.CONTEXT_RELEVANCE,
            description="Validates clause relevance to the specific query",
            weight=1.0
        )
        
        rules["document_type_consistency"] = ValidationRule(
            id="document_type_consistency",
            name="Document Type Consistency",
            rule_type=RuleType.CONSISTENCY,
            description="Ensures clauses are from appropriate document types",
            weight=0.7
        )
        
        # Completeness rules
        rules["clause_completeness"] = ValidationRule(
            id="clause_completeness",
            name="Clause Completeness Check",
            rule_type=RuleType.COMPLETENESS,
            description="Validates that clauses contain complete information",
            pattern=r".*\.$",  # Should end with proper punctuation
            weight=0.6
        )
        
        return rules
    
    def validate_clauses(
        self, 
        clauses: List[RankedClause], 
        query_context: QueryContext
    ) -> List[ValidatedClause]:
        """
        Validate a list of ranked clauses using all applicable rules.
        
        Args:
            clauses: List of ranked clauses to validate
            query_context: Context information for the query
            
        Returns:
            List of validated clauses with rule results
        """
        validated_clauses = []
        
        for clause in clauses:
            try:
                # Apply all enabled rules to the clause
                rule_results = []
                total_score = 0.0
                total_weight = 0.0
                
                for rule in self.rules.values():
                    if not rule.enabled:
                        continue
                    
                    result = self._apply_rule(rule, clause, query_context)
                    rule_results.append(result)
                    
                    if result.passed:
                        total_score += result.confidence * rule.weight
                        total_weight += rule.weight
                
                # Calculate overall validation score
                validation_score = total_score / total_weight if total_weight > 0 else 0.0
                
                # Create validated clause
                validated_clause = ValidatedClause(
                    ranked_clause=clause,
                    validation_rules_passed=[r.rule_id for r in rule_results if r.passed],
                    validation_score=validation_score
                )
                
                validated_clauses.append(validated_clause)
                
                logger.debug(
                    f"Validated clause {clause.chunk_id} with score {validation_score:.3f}, "
                    f"passed {len([r for r in rule_results if r.passed])}/{len(rule_results)} rules"
                )
                
            except Exception as e:
                logger.error(f"Error validating clause {clause.chunk_id}: {e}")
                # Create validated clause with minimal validation
                validated_clause = ValidatedClause(
                    ranked_clause=clause,
                    validation_rules_passed=[],
                    validation_score=0.5  # Neutral score for failed validation
                )
                validated_clauses.append(validated_clause)
        
        return validated_clauses
    
    def _apply_rule(
        self, 
        rule: ValidationRule, 
        clause: RankedClause, 
        query_context: QueryContext
    ) -> RuleResult:
        """Apply a specific rule to a clause."""
        try:
            if rule.rule_type == RuleType.LEGAL_COMPLIANCE:
                return self._apply_legal_compliance_rule(rule, clause, query_context)
            elif rule.rule_type == RuleType.COMPLETENESS:
                return self._apply_completeness_rule(rule, clause, query_context)
            elif rule.rule_type == RuleType.CONSISTENCY:
                return self._apply_consistency_rule(rule, clause, query_context)
            elif rule.rule_type == RuleType.CONTEXT_RELEVANCE:
                return self._apply_context_relevance_rule(rule, clause, query_context)
            else:
                return RuleResult(
                    rule_id=rule.id,
                    passed=True,
                    confidence=0.5,
                    message="Unknown rule type"
                )
        except Exception as e:
            logger.error(f"Error applying rule {rule.id}: {e}")
            return RuleResult(
                rule_id=rule.id,
                passed=False,
                confidence=0.0,
                message=f"Rule application failed: {str(e)}"
            )
    
    def _apply_legal_compliance_rule(
        self, 
        rule: ValidationRule, 
        clause: RankedClause, 
        query_context: QueryContext
    ) -> RuleResult:
        """Apply legal compliance rules."""
        clause_text = clause.content.lower()
        
        if rule.id == "legal_coverage_consistency":
            # Check for coverage consistency
            has_coverage_terms = any(keyword in clause_text for keyword in rule.keywords)
            
            # Check for contradictory statements
            contradictory_patterns = [
                (r"covered.*not covered", "contradictory coverage statement"),
                (r"includes.*excludes.*same", "contradictory inclusion/exclusion"),
            ]
            
            has_contradiction = any(
                re.search(pattern, clause_text) for pattern, _ in contradictory_patterns
            )
            
            if has_coverage_terms and not has_contradiction:
                return RuleResult(
                    rule_id=rule.id,
                    passed=True,
                    confidence=0.9,
                    message="Coverage terms are consistent"
                )
            else:
                return RuleResult(
                    rule_id=rule.id,
                    passed=False,
                    confidence=0.3,
                    message="Potential coverage inconsistency detected"
                )
        
        elif rule.id == "exclusion_clarity":
            # Check for clear exclusion statements
            exclusion_indicators = ["exclude", "excluded", "not covered", "limitation", "restriction"]
            has_exclusion = any(indicator in clause_text for indicator in exclusion_indicators)
            
            if has_exclusion:
                # Check if exclusion is clearly stated
                clear_patterns = [
                    r"specifically excludes?",
                    r"does not cover",
                    r"is not covered",
                    r"are excluded"
                ]
                
                is_clear = any(re.search(pattern, clause_text) for pattern in clear_patterns)
                
                return RuleResult(
                    rule_id=rule.id,
                    passed=is_clear,
                    confidence=0.8 if is_clear else 0.4,
                    message="Exclusion clearly stated" if is_clear else "Exclusion may be ambiguous"
                )
            else:
                return RuleResult(
                    rule_id=rule.id,
                    passed=True,
                    confidence=0.7,
                    message="No exclusions to validate"
                )
        
        return RuleResult(
            rule_id=rule.id,
            passed=True,
            confidence=0.5,
            message="Legal compliance check completed"
        )
    
    def _apply_completeness_rule(
        self, 
        rule: ValidationRule, 
        clause: RankedClause, 
        query_context: QueryContext
    ) -> RuleResult:
        """Apply completeness rules."""
        clause_text = clause.content
        
        if rule.id == "condition_completeness":
            # Check for condition keywords
            condition_keywords = ["condition", "requirement", "must", "shall", "provided that"]
            has_conditions = any(keyword in clause_text.lower() for keyword in condition_keywords)
            
            if has_conditions:
                # Check if conditions are complete (have specific details)
                specific_patterns = [
                    r"\d+\s*(days?|months?|years?)",  # Time periods
                    r"\$\d+",  # Dollar amounts
                    r"\d+%",   # Percentages
                    r"Schedule [A-Z]",  # Schedule references
                ]
                
                has_specifics = any(re.search(pattern, clause_text) for pattern in specific_patterns)
                
                return RuleResult(
                    rule_id=rule.id,
                    passed=has_specifics,
                    confidence=0.8 if has_specifics else 0.4,
                    message="Conditions are specific" if has_specifics else "Conditions may lack specificity"
                )
            else:
                return RuleResult(
                    rule_id=rule.id,
                    passed=True,
                    confidence=0.7,
                    message="No conditions to validate"
                )
        
        elif rule.id == "clause_completeness":
            # Check if clause appears complete
            if rule.pattern:
                matches_pattern = bool(re.search(rule.pattern, clause_text))
                min_length = len(clause_text.split()) >= 5  # At least 5 words
                
                is_complete = matches_pattern and min_length
                
                return RuleResult(
                    rule_id=rule.id,
                    passed=is_complete,
                    confidence=0.7 if is_complete else 0.3,
                    message="Clause appears complete" if is_complete else "Clause may be incomplete"
                )
        
        return RuleResult(
            rule_id=rule.id,
            passed=True,
            confidence=0.5,
            message="Completeness check completed"
        )
    
    def _apply_consistency_rule(
        self, 
        rule: ValidationRule, 
        clause: RankedClause, 
        query_context: QueryContext
    ) -> RuleResult:
        """Apply consistency rules."""
        if rule.id == "document_type_consistency":
            # Check if document type is appropriate for the query
            doc_type = clause.metadata.document_type.value
            query_text = query_context.query.lower()
            
            # Define appropriate document types for different query types
            query_doc_mapping = {
                "insurance": ["pdf", "docx"],
                "policy": ["pdf", "docx"],
                "coverage": ["pdf", "docx"],
                "legal": ["pdf", "docx"],
                "contract": ["pdf", "docx"],
                "email": ["email"],
                "correspondence": ["email"]
            }
            
            appropriate_types = []
            for query_term, doc_types in query_doc_mapping.items():
                if query_term in query_text:
                    appropriate_types.extend(doc_types)
            
            if not appropriate_types:  # No specific requirements
                return RuleResult(
                    rule_id=rule.id,
                    passed=True,
                    confidence=0.7,
                    message="No specific document type requirements"
                )
            
            is_appropriate = doc_type in appropriate_types
            
            return RuleResult(
                rule_id=rule.id,
                passed=is_appropriate,
                confidence=0.8 if is_appropriate else 0.4,
                message=f"Document type {doc_type} is appropriate" if is_appropriate 
                       else f"Document type {doc_type} may not be optimal"
            )
        
        return RuleResult(
            rule_id=rule.id,
            passed=True,
            confidence=0.5,
            message="Consistency check completed"
        )
    
    def _apply_context_relevance_rule(
        self, 
        rule: ValidationRule, 
        clause: RankedClause, 
        query_context: QueryContext
    ) -> RuleResult:
        """Apply context relevance rules."""
        if rule.id == "query_relevance":
            # Check relevance based on similarity score and keyword overlap
            similarity_threshold = 0.7
            
            # Calculate keyword overlap
            query_words = set(query_context.query.lower().split())
            clause_words = set(clause.content.lower().split())
            
            overlap = len(query_words.intersection(clause_words))
            total_unique = len(query_words.union(clause_words))
            keyword_score = overlap / total_unique if total_unique > 0 else 0
            
            # Combine similarity score and keyword overlap
            combined_relevance = (clause.similarity_score * 0.7 + keyword_score * 0.3)
            
            is_relevant = combined_relevance >= similarity_threshold
            
            return RuleResult(
                rule_id=rule.id,
                passed=is_relevant,
                confidence=combined_relevance,
                message=f"Relevance score: {combined_relevance:.3f}",
                details={
                    "similarity_score": clause.similarity_score,
                    "keyword_overlap": keyword_score,
                    "combined_relevance": combined_relevance
                }
            )
        
        return RuleResult(
            rule_id=rule.id,
            passed=True,
            confidence=0.5,
            message="Context relevance check completed"
        )
    
    def add_rule(self, rule: ValidationRule) -> None:
        """Add a new validation rule."""
        self.rules[rule.id] = rule
        logger.info(f"Added validation rule: {rule.id}")
    
    def remove_rule(self, rule_id: str) -> bool:
        """Remove a validation rule."""
        if rule_id in self.rules:
            del self.rules[rule_id]
            logger.info(f"Removed validation rule: {rule_id}")
            return True
        return False
    
    def enable_rule(self, rule_id: str) -> bool:
        """Enable a validation rule."""
        if rule_id in self.rules:
            self.rules[rule_id].enabled = True
            logger.info(f"Enabled validation rule: {rule_id}")
            return True
        return False
    
    def disable_rule(self, rule_id: str) -> bool:
        """Disable a validation rule."""
        if rule_id in self.rules:
            self.rules[rule_id].enabled = False
            logger.info(f"Disabled validation rule: {rule_id}")
            return True
        return False
    
    def get_rule_info(self) -> Dict[str, Dict[str, Any]]:
        """Get information about all rules."""
        return {
            rule_id: {
                "name": rule.name,
                "type": rule.rule_type.value,
                "description": rule.description,
                "weight": rule.weight,
                "enabled": rule.enabled
            }
            for rule_id, rule in self.rules.items()
        }
    
    def health_check(self) -> bool:
        """Check if the rule engine is healthy."""
        try:
            return len(self.rules) > 0 and any(rule.enabled for rule in self.rules.values())
        except Exception:
            return False


class RuleBasedValidator:
    """Rule-based validator for clause validation and consistency checking."""
    
    def __init__(self):
        """Initialize the rule-based validator."""
        self.rule_engine = RuleEngine()
        logger.info("Initialized rule-based validator")
    
    async def validate_clauses(
        self,
        clauses: List[RankedClause],
        query_intent: Optional[str] = None
    ) -> Dict[str, List[RuleValidationResult]]:
        """
        Validate clauses using rule-based system.
        
        Args:
            clauses: List of ranked clauses to validate
            query_intent: Optional query intent for context
            
        Returns:
            Dictionary mapping clause content to validation results
        """
        try:
            validation_results = {}
            
            for clause in clauses:
                # Create query context
                query_context = QueryContext(
                    query="",  # Will be set based on clause context
                    intent=query_intent
                )
                
                # Apply all rules to the clause
                rule_results = []
                passed_rules = []
                failed_rules = []
                total_score = 0.0
                total_weight = 0.0
                
                for rule in self.rule_engine.rules.values():
                    if not rule.enabled:
                        continue
                    
                    result = self.rule_engine._apply_rule(rule, clause, query_context)
                    rule_results.append(result)
                    
                    if result.passed:
                        passed_rules.append(result.rule_id)
                        total_score += result.confidence * rule.weight
                    else:
                        failed_rules.append(result.rule_id)
                    
                    total_weight += rule.weight
                
                # Calculate overall validation score
                overall_score = total_score / total_weight if total_weight > 0 else 0.0
                
                # Create validation result
                validation_result = RuleValidationResult(
                    clause_id=clause.chunk_id,
                    rule_results=rule_results,
                    overall_score=overall_score,
                    passed_rules=passed_rules,
                    failed_rules=failed_rules
                )
                
                validation_results[clause.content] = [validation_result]
                
                logger.debug(
                    f"Validated clause {clause.chunk_id}: "
                    f"score={overall_score:.3f}, "
                    f"passed={len(passed_rules)}, "
                    f"failed={len(failed_rules)}"
                )
            
            return validation_results
            
        except Exception as e:
            logger.error(f"Error validating clauses: {e}")
            return {}
    
    async def check_consistency(
        self,
        clauses: List[RankedClause]
    ) -> Dict[str, Any]:
        """
        Check consistency across multiple clauses.
        
        Args:
            clauses: List of ranked clauses to check for consistency
            
        Returns:
            Dictionary with consistency check results
        """
        try:
            consistency_issues = []
            
            # Check for contradictory statements
            coverage_clauses = []
            exclusion_clauses = []
            
            for clause in clauses:
                content_lower = clause.content.lower()
                
                # Identify coverage vs exclusion clauses
                if any(term in content_lower for term in ["covered", "includes", "benefits"]):
                    coverage_clauses.append(clause)
                elif any(term in content_lower for term in ["excluded", "not covered", "limitation"]):
                    exclusion_clauses.append(clause)
            
            # Check for contradictions between coverage and exclusions
            for coverage_clause in coverage_clauses:
                for exclusion_clause in exclusion_clauses:
                    # Simple keyword overlap check
                    coverage_words = set(coverage_clause.content.lower().split())
                    exclusion_words = set(exclusion_clause.content.lower().split())
                    
                    # Look for significant overlap that might indicate contradiction
                    overlap = coverage_words.intersection(exclusion_words)
                    significant_overlap = len(overlap) > 3  # More than 3 common words
                    
                    if significant_overlap:
                        consistency_issues.append({
                            "type": "potential_contradiction",
                            "coverage_clause": coverage_clause.chunk_id,
                            "exclusion_clause": exclusion_clause.chunk_id,
                            "overlap_words": list(overlap),
                            "severity": "medium"
                        })
            
            # Check for duplicate or near-duplicate clauses
            for i, clause1 in enumerate(clauses):
                for j, clause2 in enumerate(clauses[i+1:], i+1):
                    similarity = self._calculate_clause_similarity(clause1.content, clause2.content)
                    
                    if similarity > 0.8:  # High similarity threshold
                        consistency_issues.append({
                            "type": "duplicate_content",
                            "clause1": clause1.chunk_id,
                            "clause2": clause2.chunk_id,
                            "similarity": similarity,
                            "severity": "low"
                        })
            
            # Check for missing context or incomplete information
            incomplete_clauses = []
            for clause in clauses:
                if self._is_clause_incomplete(clause.content):
                    incomplete_clauses.append({
                        "clause_id": clause.chunk_id,
                        "reason": "appears_incomplete",
                        "severity": "medium"
                    })
            
            if incomplete_clauses:
                consistency_issues.extend(incomplete_clauses)
            
            return {
                "consistent": len(consistency_issues) == 0,
                "issues": consistency_issues,
                "total_clauses_checked": len(clauses),
                "issue_count": len(consistency_issues)
            }
            
        except Exception as e:
            logger.error(f"Error checking consistency: {e}")
            return {
                "consistent": True,
                "issues": [],
                "error": str(e)
            }
    
    def _calculate_clause_similarity(self, content1: str, content2: str) -> float:
        """Calculate similarity between two clause contents."""
        words1 = set(content1.lower().split())
        words2 = set(content2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0
    
    def _is_clause_incomplete(self, content: str) -> bool:
        """Check if a clause appears incomplete."""
        # Check for common indicators of incomplete clauses
        incomplete_indicators = [
            len(content.split()) < 5,  # Too short
            not content.strip().endswith(('.', '!', '?', ';', ':')),  # No proper ending
            content.count('(') != content.count(')'),  # Unmatched parentheses
            '...' in content,  # Ellipsis indicating truncation
            content.endswith(','),  # Ends with comma
        ]
        
        return any(incomplete_indicators)
    
    def add_custom_rule(self, rule: ValidationRule) -> None:
        """Add a custom validation rule."""
        self.rule_engine.add_rule(rule)
    
    def remove_rule(self, rule_id: str) -> bool:
        """Remove a validation rule."""
        return self.rule_engine.remove_rule(rule_id)
    
    def enable_rule(self, rule_id: str) -> bool:
        """Enable a validation rule."""
        return self.rule_engine.enable_rule(rule_id)
    
    def disable_rule(self, rule_id: str) -> bool:
        """Disable a validation rule."""
        return self.rule_engine.disable_rule(rule_id)
    
    def get_rule_info(self) -> Dict[str, Dict[str, Any]]:
        """Get information about all validation rules."""
        return self.rule_engine.get_rule_info()
    
    def health_check(self) -> bool:
        """Check if the validator is healthy."""
        try:
            return self.rule_engine.health_check()
        except Exception:
            return False