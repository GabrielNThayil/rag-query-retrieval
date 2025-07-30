"""
Decision classification system for insurance policy analysis.
"""
import logging
import re
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass
from enum import Enum

from app.models import RankedClause, DecisionType, QueryContext

logger = logging.getLogger(__name__)


@dataclass
class ClassificationRule:
    """Rule for decision classification."""
    rule_id: str
    decision_type: DecisionType
    keywords: List[str]
    patterns: List[str]
    weight: float
    context_required: bool = False


@dataclass
class ConditionExtraction:
    """Extracted condition from policy text."""
    condition_text: str
    condition_type: str  # e.g., "deductible", "waiting_period", "pre_authorization"
    requirements: List[str]
    numeric_values: List[Dict[str, Any]]  # e.g., {"value": 500, "unit": "dollars", "type": "deductible"}
    time_periods: List[Dict[str, Any]]  # e.g., {"value": 30, "unit": "days", "type": "waiting_period"}


@dataclass
class ClassificationResult:
    """Result of decision classification."""
    decision_type: DecisionType
    confidence_score: float
    primary_reasons: List[str]
    conditions_extracted: List[ConditionExtraction]
    supporting_evidence: List[str]
    uncertainty_factors: List[str]
    metadata: Dict[str, Any]


class DecisionClassifier:
    """Classifier for determining coverage decisions from policy clauses."""
    
    def __init__(self):
        """Initialize the decision classifier."""
        self.classification_rules = self._initialize_classification_rules()
        self.condition_patterns = self._initialize_condition_patterns()
        self.numeric_patterns = self._initialize_numeric_patterns()
        
        logger.info("Initialized decision classifier")
    
    def _initialize_classification_rules(self) -> List[ClassificationRule]:
        """Initialize classification rules for different decision types."""
        rules = []
        
        # COVERED rules
        rules.extend([
            ClassificationRule(
                rule_id="explicit_coverage",
                decision_type=DecisionType.COVERED,
                keywords=["covered", "covers", "includes", "benefits include", "policy covers"],
                patterns=[
                    r"this policy covers?",
                    r"coverage includes?",
                    r"benefits include",
                    r"covered under this policy",
                    r"eligible for coverage"
                ],
                weight=0.9
            ),
            ClassificationRule(
                rule_id="benefit_enumeration",
                decision_type=DecisionType.COVERED,
                keywords=["benefit", "covered service", "eligible expense"],
                patterns=[
                    r"the following (?:are|services are) covered",
                    r"benefits include the following",
                    r"covered services include"
                ],
                weight=0.85
            )
        ])
        
        # EXCLUDED rules
        rules.extend([
            ClassificationRule(
                rule_id="explicit_exclusion",
                decision_type=DecisionType.EXCLUDED,
                keywords=["excluded", "excludes", "not covered", "does not cover", "limitation"],
                patterns=[
                    r"specifically excludes?",
                    r"does not cover",
                    r"is not covered",
                    r"are excluded",
                    r"this policy excludes",
                    r"coverage does not include"
                ],
                weight=0.95
            ),
            ClassificationRule(
                rule_id="limitation_clause",
                decision_type=DecisionType.EXCLUDED,
                keywords=["limitation", "restricted", "prohibited", "not eligible"],
                patterns=[
                    r"subject to the following limitations",
                    r"coverage is limited to",
                    r"not eligible for"
                ],
                weight=0.8
            )
        ])
        
        # CONDITIONAL rules
        rules.extend([
            ClassificationRule(
                rule_id="conditional_coverage",
                decision_type=DecisionType.CONDITIONAL,
                keywords=["subject to", "provided that", "if", "when", "upon", "after"],
                patterns=[
                    r"coverage is subject to",
                    r"provided that",
                    r"if the following conditions",
                    r"when (?:the )?following (?:conditions|requirements)",
                    r"upon (?:meeting|satisfaction of)",
                    r"after (?:the )?(?:deductible|waiting period)"
                ],
                weight=0.85,
                context_required=True
            ),
            ClassificationRule(
                rule_id="requirement_based",
                decision_type=DecisionType.CONDITIONAL,
                keywords=["requires", "must", "shall", "condition", "requirement"],
                patterns=[
                    r"requires? (?:prior )?authorization",
                    r"must (?:be|meet|satisfy)",
                    r"shall (?:be|meet|satisfy)",
                    r"following conditions? (?:must )?be met"
                ],
                weight=0.8,
                context_required=True
            )
        ])
        
        return rules
    
    def _initialize_condition_patterns(self) -> Dict[str, List[str]]:
        """Initialize patterns for extracting specific condition types."""
        return {
            "deductible": [
                r"deductible of \$?(\d+(?:,\d{3})*(?:\.\d{2})?)",
                r"annual deductible of \$?(\d+(?:,\d{3})*(?:\.\d{2})?)",
                r"(\$?\d+(?:,\d{3})*(?:\.\d{2})?) deductible"
            ],
            "waiting_period": [
                r"waiting period of (\d+) (days?|months?|years?)",
                r"(\d+)[-\s](day|month|year) waiting period",
                r"after (\d+) (days?|months?|years?) from"
            ],
            "pre_authorization": [
                r"requires? (?:prior )?(?:pre-?)?authorization",
                r"pre-?approval (?:is )?required",
                r"must be authorized in advance"
            ],
            "copayment": [
                r"copayment of \$?(\d+(?:\.\d{2})?)",
                r"co-?pay of \$?(\d+(?:\.\d{2})?)",
                r"\$?(\d+(?:\.\d{2})?) co-?pay"
            ],
            "coinsurance": [
                r"(\d+)% coinsurance",
                r"coinsurance of (\d+)%",
                r"(\d+) percent coinsurance"
            ],
            "maximum_benefit": [
                r"maximum (?:annual )?benefit of \$?(\d+(?:,\d{3})*(?:\.\d{2})?)",
                r"up to \$?(\d+(?:,\d{3})*(?:\.\d{2})?)",
                r"not to exceed \$?(\d+(?:,\d{3})*(?:\.\d{2})?)"
            ]
        }
    
    def _initialize_numeric_patterns(self) -> Dict[str, str]:
        """Initialize patterns for extracting numeric values."""
        return {
            "currency": r"\$?(\d+(?:,\d{3})*(?:\.\d{2})?)",
            "percentage": r"(\d+(?:\.\d+)?)%",
            "time_period": r"(\d+)\s*(days?|months?|years?|weeks?)",
            "age": r"(\d+)\s*years? of age",
            "count": r"(\d+)\s*(?:times?|visits?|sessions?)"
        }
    
    def classify_decision(
        self,
        query: str,
        ranked_clauses: List[RankedClause],
        query_context: Optional[QueryContext] = None
    ) -> ClassificationResult:
        """
        Classify the decision based on query and policy clauses.
        
        Args:
            query: The user's question
            ranked_clauses: List of relevant policy clauses
            query_context: Optional query context for additional information
            
        Returns:
            ClassificationResult with decision and supporting information
        """
        try:
            logger.info(f"Classifying decision for query: '{query[:50]}...'")
            
            # Combine all clause text for analysis
            combined_text = " ".join([clause.content for clause in ranked_clauses])
            
            # Apply classification rules
            rule_scores = self._apply_classification_rules(combined_text, query)
            
            # Determine primary decision
            primary_decision, confidence = self._determine_primary_decision(rule_scores)
            
            # Extract conditions and requirements
            conditions = self._extract_conditions(combined_text, ranked_clauses)
            
            # Identify supporting evidence
            supporting_evidence = self._identify_supporting_evidence(
                ranked_clauses, primary_decision
            )
            
            # Identify uncertainty factors
            uncertainty_factors = self._identify_uncertainty_factors(
                combined_text, rule_scores, ranked_clauses
            )
            
            # Get primary reasons for the decision
            primary_reasons = self._get_primary_reasons(rule_scores, primary_decision)
            
            # Create metadata
            metadata = self._create_classification_metadata(
                query, ranked_clauses, rule_scores, query_context
            )
            
            result = ClassificationResult(
                decision_type=primary_decision,
                confidence_score=confidence,
                primary_reasons=primary_reasons,
                conditions_extracted=conditions,
                supporting_evidence=supporting_evidence,
                uncertainty_factors=uncertainty_factors,
                metadata=metadata
            )
            
            logger.info(
                f"Classification completed: {primary_decision.value} "
                f"(confidence: {confidence:.3f})"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Error in decision classification: {e}")
            return self._create_fallback_classification(query, ranked_clauses)
    
    def _apply_classification_rules(
        self, 
        text: str, 
        query: str
    ) -> Dict[DecisionType, List[Tuple[str, float]]]:
        """Apply classification rules to text and return scores."""
        rule_scores = {
            DecisionType.COVERED: [],
            DecisionType.EXCLUDED: [],
            DecisionType.CONDITIONAL: [],
            DecisionType.UNCLEAR: []
        }
        
        text_lower = text.lower()
        query_lower = query.lower()
        
        for rule in self.classification_rules:
            score = 0.0
            matched_evidence = []
            
            # Check keyword matches
            keyword_matches = sum(1 for keyword in rule.keywords if keyword in text_lower)
            if keyword_matches > 0:
                score += (keyword_matches / len(rule.keywords)) * 0.6
                matched_evidence.extend([kw for kw in rule.keywords if kw in text_lower])
            
            # Check pattern matches
            pattern_matches = 0
            for pattern in rule.patterns:
                if re.search(pattern, text_lower):
                    pattern_matches += 1
                    matched_evidence.append(f"pattern: {pattern}")
            
            if pattern_matches > 0:
                score += (pattern_matches / len(rule.patterns)) * 0.4
            
            # Apply context requirements
            if rule.context_required:
                # Check if query context supports this classification
                query_support = self._check_query_context_support(query_lower, rule)
                score *= query_support
            
            # Apply rule weight
            final_score = score * rule.weight
            
            if final_score > 0.1:  # Only include meaningful scores
                rule_scores[rule.decision_type].append((rule.rule_id, final_score))
        
        return rule_scores
    
    def _check_query_context_support(self, query: str, rule: ClassificationRule) -> float:
        """Check if query context supports the classification rule."""
        # For conditional rules, check if query asks about conditions
        if rule.decision_type == DecisionType.CONDITIONAL:
            conditional_indicators = [
                "when", "how", "what conditions", "requirements", "if", "under what circumstances"
            ]
            if any(indicator in query for indicator in conditional_indicators):
                return 1.0
            return 0.7  # Reduced support but not eliminated
        
        return 1.0  # Full support for other rule types
    
    def _determine_primary_decision(
        self, 
        rule_scores: Dict[DecisionType, List[Tuple[str, float]]]
    ) -> Tuple[DecisionType, float]:
        """Determine the primary decision and confidence score."""
        # Calculate aggregate scores for each decision type
        aggregate_scores = {}
        for decision_type, scores in rule_scores.items():
            if scores:
                # Use weighted average of top scores
                sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)
                top_scores = [score for _, score in sorted_scores[:3]]  # Top 3 scores
                aggregate_scores[decision_type] = sum(top_scores) / len(top_scores)
            else:
                aggregate_scores[decision_type] = 0.0
        
        # Find the decision type with highest score
        primary_decision = max(aggregate_scores, key=aggregate_scores.get)
        primary_score = aggregate_scores[primary_decision]
        
        # Calculate confidence based on score separation
        sorted_scores = sorted(aggregate_scores.values(), reverse=True)
        if len(sorted_scores) > 1:
            score_separation = sorted_scores[0] - sorted_scores[1]
            confidence = min(primary_score + score_separation * 0.2, 1.0)
        else:
            confidence = primary_score
        
        # If no strong classification, default to UNCLEAR
        if confidence < 0.3:
            primary_decision = DecisionType.UNCLEAR
            confidence = 0.5
        
        return primary_decision, confidence
    
    def _extract_conditions(
        self, 
        text: str, 
        clauses: List[RankedClause]
    ) -> List[ConditionExtraction]:
        """Extract conditions and requirements from policy text."""
        conditions = []
        
        for condition_type, patterns in self.condition_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    # Extract the condition text (broader context)
                    start = max(0, match.start() - 50)
                    end = min(len(text), match.end() + 50)
                    condition_text = text[start:end].strip()
                    
                    # Extract numeric values and time periods
                    numeric_values = self._extract_numeric_values(match.group())
                    time_periods = self._extract_time_periods(match.group())
                    
                    # Extract requirements
                    requirements = self._extract_requirements(condition_text)
                    
                    condition = ConditionExtraction(
                        condition_text=condition_text,
                        condition_type=condition_type,
                        requirements=requirements,
                        numeric_values=numeric_values,
                        time_periods=time_periods
                    )
                    conditions.append(condition)
        
        return conditions
    
    def _extract_numeric_values(self, text: str) -> List[Dict[str, Any]]:
        """Extract numeric values from text."""
        values = []
        
        for value_type, pattern in self.numeric_patterns.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                if value_type == "currency":
                    values.append({
                        "value": float(match.group(1).replace(",", "")),
                        "type": "currency",
                        "unit": "dollars",
                        "raw_text": match.group()
                    })
                elif value_type == "percentage":
                    values.append({
                        "value": float(match.group(1)),
                        "type": "percentage",
                        "unit": "percent",
                        "raw_text": match.group()
                    })
                elif value_type == "time_period":
                    values.append({
                        "value": int(match.group(1)),
                        "type": "time_period",
                        "unit": match.group(2),
                        "raw_text": match.group()
                    })
        
        return values
    
    def _extract_time_periods(self, text: str) -> List[Dict[str, Any]]:
        """Extract time periods from text."""
        time_periods = []
        
        time_pattern = r"(\d+)\s*(days?|months?|years?|weeks?)"
        matches = re.finditer(time_pattern, text, re.IGNORECASE)
        
        for match in matches:
            time_periods.append({
                "value": int(match.group(1)),
                "unit": match.group(2).lower(),
                "raw_text": match.group()
            })
        
        return time_periods
    
    def _extract_requirements(self, text: str) -> List[str]:
        """Extract requirements from condition text."""
        requirements = []
        
        requirement_patterns = [
            r"must (?:be |have |meet |satisfy )?([^.]+)",
            r"shall (?:be |have |meet |satisfy )?([^.]+)",
            r"requires? ([^.]+)",
            r"(?:is |are )?required to ([^.]+)",
            r"provided that ([^.]+)"
        ]
        
        for pattern in requirement_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                requirement = match.group(1).strip()
                if len(requirement) > 5:  # Filter out very short matches
                    requirements.append(requirement)
        
        return requirements
    
    def _identify_supporting_evidence(
        self, 
        clauses: List[RankedClause], 
        decision: DecisionType
    ) -> List[str]:
        """Identify supporting evidence for the decision."""
        evidence = []
        
        # Keywords that support each decision type
        evidence_keywords = {
            DecisionType.COVERED: ["covered", "includes", "benefits", "eligible"],
            DecisionType.EXCLUDED: ["excluded", "not covered", "does not cover", "limitation"],
            DecisionType.CONDITIONAL: ["subject to", "provided that", "if", "when", "requires"],
            DecisionType.UNCLEAR: ["may", "might", "unclear", "ambiguous"]
        }
        
        keywords = evidence_keywords.get(decision, [])
        
        for clause in clauses[:5]:  # Top 5 clauses
            clause_lower = clause.content.lower()
            for keyword in keywords:
                if keyword in clause_lower:
                    # Extract sentence containing the keyword
                    sentences = clause.content.split('.')
                    for sentence in sentences:
                        if keyword in sentence.lower():
                            evidence.append(sentence.strip())
                            break
        
        return evidence[:3]  # Limit to top 3 pieces of evidence
    
    def _identify_uncertainty_factors(
        self, 
        text: str, 
        rule_scores: Dict[DecisionType, List[Tuple[str, float]]], 
        clauses: List[RankedClause]
    ) -> List[str]:
        """Identify factors that create uncertainty in the decision."""
        uncertainty_factors = []
        
        # Check for conflicting signals
        decision_counts = {dt: len(scores) for dt, scores in rule_scores.items() if scores}
        if len([dt for dt, count in decision_counts.items() if count > 0]) > 1:
            uncertainty_factors.append("Conflicting policy language detected")
        
        # Check for ambiguous language
        ambiguous_terms = ["may", "might", "could", "generally", "typically", "usually"]
        if any(term in text.lower() for term in ambiguous_terms):
            uncertainty_factors.append("Ambiguous policy language present")
        
        # Check for incomplete information
        if len(clauses) < 3:
            uncertainty_factors.append("Limited policy information available")
        
        # Check for complex conditions
        complex_indicators = ["except", "unless", "however", "but", "notwithstanding"]
        if any(indicator in text.lower() for indicator in complex_indicators):
            uncertainty_factors.append("Complex conditional language present")
        
        return uncertainty_factors
    
    def _get_primary_reasons(
        self, 
        rule_scores: Dict[DecisionType, List[Tuple[str, float]]], 
        decision: DecisionType
    ) -> List[str]:
        """Get primary reasons for the decision."""
        reasons = []
        
        decision_scores = rule_scores.get(decision, [])
        if decision_scores:
            # Get top scoring rules
            top_rules = sorted(decision_scores, key=lambda x: x[1], reverse=True)[:3]
            
            reason_map = {
                "explicit_coverage": "Policy explicitly states coverage",
                "benefit_enumeration": "Item listed in covered benefits",
                "explicit_exclusion": "Policy explicitly excludes this item",
                "limitation_clause": "Coverage limited by policy terms",
                "conditional_coverage": "Coverage depends on meeting conditions",
                "requirement_based": "Specific requirements must be met"
            }
            
            for rule_id, score in top_rules:
                if rule_id in reason_map:
                    reasons.append(reason_map[rule_id])
        
        if not reasons:
            reasons.append("Based on analysis of available policy language")
        
        return reasons
    
    def _create_classification_metadata(
        self,
        query: str,
        clauses: List[RankedClause],
        rule_scores: Dict[DecisionType, List[Tuple[str, float]]],
        query_context: Optional[QueryContext]
    ) -> Dict[str, Any]:
        """Create metadata for the classification result."""
        metadata = {
            "query": query,
            "clauses_analyzed": len(clauses),
            "rule_scores": {
                dt.value: [(rule_id, score) for rule_id, score in scores]
                for dt, scores in rule_scores.items()
            },
            "classification_method": "rule_based_with_pattern_matching"
        }
        
        if query_context:
            metadata["query_context"] = {
                "intent": query_context.intent,
                "entities": query_context.entities
            }
        
        return metadata
    
    def _create_fallback_classification(
        self, 
        query: str, 
        clauses: List[RankedClause]
    ) -> ClassificationResult:
        """Create fallback classification when main process fails."""
        return ClassificationResult(
            decision_type=DecisionType.UNCLEAR,
            confidence_score=0.0,
            primary_reasons=["Classification process encountered an error"],
            conditions_extracted=[],
            supporting_evidence=[],
            uncertainty_factors=["Technical error in classification"],
            metadata={
                "query": query,
                "clauses_analyzed": len(clauses),
                "error": True
            }
        )
    
    def get_classifier_info(self) -> Dict[str, Any]:
        """Get information about the classifier configuration."""
        return {
            "total_rules": len(self.classification_rules),
            "rules_by_type": {
                dt.value: len([r for r in self.classification_rules if r.decision_type == dt])
                for dt in DecisionType
            },
            "condition_types": list(self.condition_patterns.keys()),
            "numeric_pattern_types": list(self.numeric_patterns.keys())
        }
    
    def health_check(self) -> bool:
        """Check if the classifier is healthy."""
        try:
            return (len(self.classification_rules) > 0 and 
                   len(self.condition_patterns) > 0 and 
                   len(self.numeric_patterns) > 0)
        except Exception:
            return False