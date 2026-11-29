"""Rule-based claim extractor: timed English race commentary -> claims (notes/pipeline_design.md section 2).

Usage (human ASR captions, all pilot races):
  uv run python -I src/claims/extract.py --out data/processed/claims/human_asr.jsonl
Usage (model commentary, line-level JSONL {race_key, source, t_video, text}; claims keep the line's source,
t_video = t_end = the line's t_video):
  uv run python -I src/claims/extract.py --lines results/<run>/commentary.jsonl --out <claims.jsonl>
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
import names as N  # noqa: E402

# ---------------------------------------------------------------- vocabulary
ORDS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
        "eleventh", "twelfth"]
ORD_K = {w: i + 1 for i, w in enumerate(ORDS)}
ORD_K.update({f"{i}{s}": i for i, s in zip(range(1, 13), ["st", "nd", "rd"] + ["th"] * 9)})
NUM_K = {"two": 2, "three": 3, "four": 4, "five": 5, "2": 2, "3": 3, "4": 4, "5": 5}

HEDGE = re.compile(r" (?:maybe|perhaps|probably|possibly|might|may|could(?! only)|looks|(?:look|looking) (?:like|to be|set|beaten)|if|unless|"
                   r"appears|appear to|seems|seem to|i think|i believe|i reckon|think|likely|should|would|photo|"
                   r"photograph|too close|hard to split|going to|set to|can|cant tell|not sure)(?= )")
CONDITIONAL = re.compile(r" (?:if|unless)(?= )")  # a conditional hedges every claim in its sentence
CORRECTION = re.compile(r"^ (?:no|sorry|correction)(?= )| (?:i mean|make that|correction|sorry|rather|"
                        r"or rather|actually its|actually it is|no its|no it is|no it was)(?= )")
NEGATION = {"not", "isnt", "hasnt", "wont", "cant", "cannot", "no", "yet", "never", "doesnt", "didnt", "wasnt",
            "arent", "unable", "without"}
SUBJLESS = {"goes", "has", "is", "takes", "leads", "wins", "kicks", "opens", "draws", "extends", "holds", "will",
            "continues", "gets", "sits", "won", "beats", "drops", "fades"}
PRONOUNS = {"he", "she", "hes", "shes"}

MACROS = {
    "<S>": r"(?P<s>H\d+|P|U|L)(?:(?: ,)? (?:who|whos|which)(?= ))?",
    "<HS>": r"(?P<s>H\d+)",
    "<SC>": r"(?P<s>H\d+|P|U|L)(?: ,)?(?:(?: ,)? (?:who|whos|which)(?= ))?",  # subject, optional comma after it
    "<O>": r"(?P<o>H\d+)",
    "<ADV>": r"(?:(?:is|was|are|now|still|again|well|clearly|just|right|firmly|comfortably|already|remains|stays|"
             r"continues|continuing|to|be|will|has|have|had|got|gets|sits|sitting|racing|going|goes|it|been|"
             r"getting|then|really|also|very|soon|maybe|probably|perhaps|possibly|likely|surely|might|could|should|would|"
             r"may) )*",
    "<ORD>": r"(?P<ord>" + "|".join(sorted(ORD_K, key=len, reverse=True)) + r")",
    "<ORD2>": r"(?P<ord2>" + "|".join(sorted(ORD_K, key=len, reverse=True)) + r")",
    # ordinal guard: not "a second", "of a second", "second win/wind/favourite", "third in her trial", ...
    "<OB>": r"(?<! a )(?<! an )(?<! of )(?<! the )(?<! behind )(?<! his )(?<! her )",
    "<OG>": r"(?= )(?! (?:win|wins|wind|run|runs|time|times|favou?rite|half|"
            r"last|start|starts|string|leg|furlong|furlongs|race|day|season|lap|best|choice|pick|turn|bend|straight|"
            r"career|for|of|quarter|in her|in his|in its|in their|on debut|up|seconds|split|fastest|slowest|"
            r"lowest|highest|cap|jacket|horse|one|to last|last|lane|places|look)(?= ))",
    "<NUM>": r"(?:number )?(?P<num>one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|[0-9]+) ",
    "<M>": r"(?:(?:[a-z0-9]+ ){0,5}?(?:lengths?|necks?|heads?|nose|noses|half|quarters?|bit|margin|away) )",
    "<W2>": r"(?:[a-z0-9]+ ){0,2}?",
    # generic filler without conjunctions / list words (keeps the predicate on the nearest subject)
    "<WN2>": r"(?:(?!(?:and|then|with|but|followed|by|than|behind|of|from|while|as|is|was)\b)[a-z0-9]+ ){0,2}?",
    "<WN3>": r"(?:(?!(?:and|then|with|but|followed|by|than|behind|of|from|while|as|is|was)\b)[a-z0-9]+ ){0,3}?",
    "<W3>": r"(?:[a-z0-9]+ ){0,3}?",
    "<W4>": r"(?:[a-z0-9]+ ){0,4}?",
    "<W5>": r"(?:[a-z0-9]+ ){0,5}?",
    "<WC5>": r"(?:(?:[a-z0-9]+|,) ){0,5}?",
    "<W8>": r"(?:[a-z0-9]+ ){0,8}?",
    "<WC12>": r"(?:(?:[a-z0-9]+|,) ){0,12}?",
    # filler for "<S> ... in third": no list / clause words that would hand the ordinal to someone else
    "<WR4>": r"(?:(?:is|was|now|just|racing|sitting|sits|settling|settles|settle|settled|will|be|three|two|four|"
             r"wide|one|off|up|back|still|has|have|had|to|for|gets|got|getting|positioning|positioned|running|runs|"
             r"ran|rallied|rallies|came|comes|coming|home|finishes|finished|finishing|holds|held|holding|moving|"
             r"moves|moved|goes|going|stays|staying|already|again|also|a|length|lengths|half|setting|camp|nicely|"
             r"comfortably|tucked|in|into|at|on|the|inside|outside|rail|fence|well|keen|keenly|right|there|clear|"
             r"shuffled|pushed|eased|dropped|drops|dropping|slipped|slips|maybe|probably|perhaps|possibly|likely|"
             r"might|could|should|may) )"
             r"{0,5}?",
    "<NOORD>": r"(?:(?!(?:" + "|".join(ORDS) + r")\b)[a-z0-9]+ )",
}

GAIN_KW = (r"running on|runs on|ran on|run on|finishing (?:off )?(?:very |really |)(?:well|strongly|fast|nicely|"
           r"best|hard)|making (?:good |rapid |steady |up |)ground|makes ground|made ground|making (?:a |his |her |"
           r"their |)(?:run|bid|progress|headway)|makes (?:a |his |her )?(?:run|bid)|closing(?: in| fast| "
           r"quickly| strongly)?|closes(?: in)?|getting closer|gets closer|getting a bit closer|coming (?:home )?"
           r"(?:with a run|again|strongly|fast|home well|at them)|improving|improves|moving up|moves up|picking "
           r"them up|picks them up|working home(?: well| strongly)?|works home|launch(?:es|ing)|charging|flying|"
           r"surging|storming home|rattling home|flashing home|kicks on|kicking on|quickening|quickens|has lifted|"
           r"lifts|finds more|getting up|gets up|narrowing (?:down )?the (?:margin|gap)|cutting into|eating into|"
           r"starting to run on|starts to run on|put(?:s|ting) in a (?:big |strong |)run|swooping|gaining|"
           r"coming fast|coming late|running home(?: well| strongly| nicely| hard|)|making late ground|starts? to improve|"
           r"starting to improve|beginning to improve|comes? up alongside|came up alongside|coming up alongside|"
           r"in hot pursuit|has the momentum|comes forward|came forward|coming forward|moves forward|moving forward")
FADE_KW = (r"gone(?! (?:forward|to|clear|on|up|past|by|through|for|ahead|into|out|wide|across|around|round|with|"
           r"back to))|beaten(?! (?:H\d|a|by|half|[0-9]|one|two|three|four|five|six|seven|eight|nine|ten|about|just|"
           r"over|the|in))|dropp(?:ed|ing) (?:right |away |)(?:back|out|away)|drops (?:right |)(?:back|out|away)|"
           r"drop (?:back|out)|fad(?:es|ing|ed)|weaken(?:s|ing|ed)|tir(?:es|ing|ed)|going back(?:wards)?|goes back|"
           r"go back|gone back|losing (?:ground|touch|his place|her place|position)|loses (?:ground|touch|his place|"
           r"her place)|lost (?:ground|touch|his place|her place)|no response|under pressure|under the pump|in "
           r"trouble|struggling|falls? back|fell back|falling back|backing out|giv(?:es|ing|en) way|gave way|"
           r"shuffled back|has had enough|on the retreat|retreating|going nowhere|being passed|nothing (?:more )?"
           r"to give|left behind|yet to respond|not responding")
LAT_KW = (r"on the (?:inside|inner|outside|outer|rail|fence|far side|near side|wide outside)|(?:around|round) the "
          r"(?:outside|inside|outer|inner)|(?:two|three|four|"
          r"five|six|2|3|4|5|6) wide|out wide|wider|widest|wide(?! of the)|one off(?: the (?:rail|fence))?|down the "
          r"(?:middle|centre|center|inside|outside)|in the (?:centre|center|middle)(?! of the)|to the (?:inside|"
          r"outside|inner|outer|rail|centre|center|fence)|up the (?:rail|inside|fence)|hugging the rail|along the "
          r"rail|towards the (?:inner|inside|outside|rail|fence|centre|center)|back to the rail|box seat|on the "
          r"(?:far|near) side")
REAR_GROUP = (r"(?! (?:the |that |this )?(?:rear|back|chasing|second|following|trailing|rest|remainder|others|pack|"
              r"main|bunch|next|group behind|field behind|backmarkers|stragglers)(?= ))")
LEAD_KW = (r"(?<!then )leads" + REAR_GROUP + r"(?= (?:$|(?:,|by|a|an|one|two|three|four|half|the|them|now|again|still|on|into|at|"
           r"with|from|to|comfortably|clearly|narrowly|here|and|as|but|over|in|for|going|turning|heading|"
           r"approaching|coming|round|around|down|up|entering)(?= )))|leading(?! home| the rest| up| into| them)" + REAR_GROUP + r"|led(?! by| home| them)|takes over|took over|"
           r"hits the front|hit the front|struck the front|strikes the front|goes to the front|went to the front|"
           r"goes to the lead|gone to the lead|to the lead|to the front|into the lead|into an early lead|into a "
           r"clear lead|into the early lead|into a narrow lead|gets the lead|got the lead|has the lead|have the "
           r"lead|holds the lead|keeps the lead|takes the lead|take the lead|taken the lead|has got the lead|has "
           r"taken the lead|goes on(?! to)|kicks clear|kicked clear|goes clear|gone clear|draws clear|drew clear|"
           r"is clear|sets the pace|setting the pace|makes the running|making the running|heads them|has the "
           r"advantage|with the advantage|has the upper hand|have the upper hand|has a lead|opened up a lead|"
           r"opens up a lead|extends the lead|extends his lead|extends her lead|brings them|continu\w* to lead|does lead|"
           r"(?:has|holds|with) (?:an|the) advantage|(?:come|comes|came|cross|crosses|go|goes|went) (?:across |on )?to "
           r"lead(?! them| the field| into| home)")
LEAD_FIRST = (r"at the front|out in front|in front|on top|in the lead|the leader|leader|got the lead|getting the lead|"
              r"having got the lead|setting the pace")
WIN_KW = (r"wins|won|has won|to win it|to win|win it|wins it|takes it|takes? the (?:[a-z]+ )?win|to take the "
          r"(?:[a-z]+ )?win|gets (?:his|her|their) (?:[a-z]+ )?win(?! number)|(?:way |far |much |just |)too "
          r"(?:good|strong)|"
          r"scores|first past the post|first across the line|first over the line|crosses (?:the )?line first|"
          r"gets there|has got up|lands it|salutes|prevails|holds on to win|hangs on to win|wins the race")

# (name, phase, predicate, pattern). phase: R running, F post-finish, * both.
RULES = [
    # leads
    ("lead_s", "R", "leads", r"<S> <ADV>(?P<kw>out in front|in front|in the lead|on top|up front|at the front|"
                             r"in command|in charge)(?! of)(?= )"),
    ("lead_v", "R", "leads", r"<S> <ADV><WN2>(?P<kw>" + LEAD_KW + r")(?= )"),
    ("lead_vc", "R", "leads", r"<S> , <ADV>(?P<kw>" + LEAD_KW + r")(?= )"),  # "Respire, leads by a length"
    ("lead_k", "R", "leads", r"(?P<kw>" + LEAD_FIRST + r") (?:is |was |now is |it is |its )(?:the )?<HS>"),
    # without a verb ("In front, X", "Leader X") only when the keyword opens a clause: in "X in front, Y second"
    # the keyword belongs to X
    ("lead_k4", "R", "leads", r"(?:^ |(?<!H\d )(?<!H\d\d ), |and |but |so |now |then |yes )(?P<kw>" + LEAD_FIRST
                              + r") (?:, )?(?:the )?<HS>"),
    # "Winner Rising, in front, Morning Bell second": the bracketed keyword belongs to the horse before it
    ("lead_sc", "R", "leads", r"<S> , <ADV>(?P<kw>out in front|in front|on top|in the lead|at the front)(?= (?:,|$))"),
    ("lead_k2", "R", "leads", r"(?:^ |, )(?P<kw>leading|clear) (?:is |, )?<HS>"),
    ("lead_k3", "R", "leads", r"(?P<kw>lead) for (?:the )?(?:[a-z]+ )?(?:favourite |favorite )?<HS>"),
    ("lead_its", "R", "leads", r"(?:^ |, |and |but |so |now |yes )(?P<kw>it is|its|it was) <HS>(?! and H\d)(?! (?:, H\d+ )+(?:, )?and H\d)(?! , H\d+ , H\d)"
                              r"(?! (?:is |was |)(?:in |into |up to |up into |back in |now in |now |)<ORD>(?= ))"),
    # rank / top_k
    ("rank_s", "R", "rank", r"<S> <ADV><WR4>(?:in |into |at |to |up to |back to |back in |down to |back into |"
                            r"up into |)<OB>(?<! outside )(?<! inside )(?P<kw><ORD>)<OG>(?: place| placing| position| spot)?"),
    ("rank_app", "R", "rank", r"<HS> , the [a-z]+ (?:in )?<OB>(?P<kw><ORD>)<OG>"),
    ("rank_k", "R", "rank", r"<OB>(?P<kw><ORD>)<OG>(?: place| placing| position| spot)? (?:, )?<NOORD>{0,8}?(?:is|"
                            r"was|goes to|went to|has gone to|its|it is) (?:still |now |again |)(?:the )?<HS>"),
    ("rank_k2", "R", "rank", r"(?:^ |, )<OB>(?P<kw><ORD>)<OG>(?: place| placing)? (?:close |narrowly |)(?:, )?"
                             r"<HS>"),
    # "First eight Storm Wind, second seven Shine Road": result read-out with saddle numbers -> finishing order
    ("finnum_k", "*", "finish_rank", r"(?:^ |, |and )<OB>(?P<kw><ORD>)<OG>(?: place)? (?:, |to |is |was |)<NUM><HS>"),
    # same read-out when "number N" was resolved into the mention itself (checked in _match)
    ("finnum_k2", "*", "finish_rank", r"(?:^ |, |and )<OB>(?P<kw><ORD>)<OG>(?: place)? (?:, |to |is |was |)<HS>"),
    ("pair_r", "R", "rank_pair", r"<HS> (?:, and |, |and )(?P<s2>H\d+) (?:L )?(?:are |were |)(?:in |)(?P<kw><ORD> and "
                                 r"<ORD2>)(?= )"),
    ("topk", "R", "top_k", r"<S> <ADV><W3>(?:in|among|amongst|inside|within) the (?:first|top|leading) "
                           r"(?P<kw>(?P<n>two|three|four|five|2|3|4|5))(?= )"),
    # ahead_of
    ("ahead", "R", "ahead_of", r"<SC> <ADV><M>?(?P<kw>ahead of|in front of|clear of|in advance of) <O>"),
    ("ahead_far", "R", "ahead_of", r"<S> (?:(?:[a-z]+|,) ){0,8}?(?:one |a length |a neck |a head |half a length |"
                                   r"<M>)(?P<kw>ahead of|clear of) <O>"),
    ("followed", "R", "ahead_of", r"<S> <WC5>(?P<kw>followed by|chased by|tracked by|pursued by|shadowed by) "
                                  r"(?:by )?<O>"),
    ("behind", "R", "ahead_of", r"<O> <ADV><W2><M>?(?P<kw>behind|tracks|tracking|sits behind|sitting behind|"
                                r"in behind) <HS>"),
    ("from", "R", "ahead_of", r"^ (?:and |but |so |its |it is )?<S> (?:goes on |kicks on |is |pulls away |clear |"
                              r"still |)<M>?(?P<kw>from) <O>"),
    ("from_v", "R", "ahead_of", r"<S> <ADV><WN2>(?:goes to the front|goes on|kicks on|kicks clear|goes clear|draws "
                                r"clear|pulls away|pulls clear|kicking on|kicking on away) <M>?(?P<kw>from|away from) <O>"),
    ("past", "R", "ahead_of", r"<S> <ADV><WN2>(?P<kw>(?:goes|went|gone|sweeps|swept|races|cruises|storms|flies|flew|"
                              r"charges|surges)(?: straight| right)? past|passes|passed|overtakes|overtook) <O>"),
    ("over_m", "R", "ahead_of", r"<S> <ADV>(?:about |around |)<M>(?P<kw>over|up on|on) <O>"),
    ("lead_on", "R", "ahead_of", r"<S> <WC12>(?:has|with|holds|opened up|opens up|extends) (?:a|an|the|his|her) "
                                 r"(?:[a-z]+ )?(?:lead|advantage) (?:now )?(?:of )?<M>?(?P<kw>on|over) <O>"),
    ("by_over", "R", "ahead_of", r"<S> <WC12>by <M>(?P<kw>over|from) <O>"),
    ("leads_o", "R", "ahead_of", r"<S> <ADV>(?P<kw>leads|holds off|holding off|has the measure of) <M>?"
                                 r"(?:to |from |over )?<O>"),
    # last
    ("last_s", "R", "last", r"<S> <ADV><WN3>(?P<kw>last of all|last|at the rear|at the back|bringing up the rear|"
                            r"brings up the rear|trails the field|trailing the field|tailed off|the backmarker|"
                            r"at the tail)(?! (?:one|to|time|three|two|four|five|furlong|furlongs|start|race|week|"
                            r"year|month|run|out|of the (?!field)|of (?:this |that |these |)(?:[a-z]+ )?(?:group|bunch|pack|division|leaders|trio)|[0-9]+|and H\d|with H\d|along with|is|was|we|,|it))(?= )"),
    ("last_k2", "R", "last", r"(?P<kw>(?:the )?(?:new )?back ?marker) (?:is|was|now is|,) <HS>"),
    ("last_k", "R", "last", r"(?P<kw>last of all|at the (?:very )?(?:rear|back|tail)(?: of the field)?|bringing up "
                            r"the rear|trailing the field) (?:is |was |we find |, |it is |its )?<HS>(?! (?:and|,) "
                            r"H\d)"),
    # gaining / fading
    ("gain_s", "R", "gaining", r"<S> <ADV><WN2>(?P<kw>" + GAIN_KW + r")(?= )"),
    ("gain_k", "R", "gaining", r"(?:^ |, |and |but |so )(?P<kw>here comes|here come|flashing home is|finishing "
                               r"(?:off )?(?:very )?(?:well|fast|strongly) is|running on (?:is |, )?|closing "
                               r"(?:fast )?is|coming (?:fast|late|with a run) is|getting up late is|getting closer "
                               r"is|making ground is|improving is) ?<HS>"),
    # inverted clause: "<predicate phrase> (late) is <horse>" belongs to the horse after "is"
    ("gain_k2", "R", "gaining", r"(?P<kw>" + GAIN_KW + r") (?:late |now |still |again |)(?:is|was) <HS>"),
    ("fade_k", "R", "fading", r"(?P<kw>" + FADE_KW + r") (?:now |still |)(?:is|was) <HS>"),
    ("lat_k3", "R", "lateral", r"(?P<kw>" + LAT_KW + r") (?:now |still |)(?:is|was) (?:the )?<HS>"),
    ("fade_s", "R", "fading", r"<S> <ADV><WN2>(?P<kw>" + FADE_KW + r")(?= )"),
    # lateral
    ("lat_s", "R", "lateral", r"<S> <ADV><WN3>(?P<kw>" + LAT_KW + r")(?= )(?: now)?(?: of <O>)?"),
    ("lat_k2", "R", "lateral", r"(?P<kw>(?:the )?(?:inside|outside|outer|inner|rail|fence|centre|center)|wider|widest) "
                               r"(?:is|was) (?:the )?<HS>"),
    ("lat_k", "R", "lateral", r"(?:^ |, |and |but |with |the grey |the gray )(?:then )?(?P<kw>(?:on |to |further |out |down )?"
                              r"(?:the )?(?:inside|outside|outer|inner|wide|rail|centre|center)) (?:is |, |it is |"
                              r"its |now |)(?:the )?<HS>"),
    # wins (both phases); assertive wins in the running phase switch to the post-finish phase
    ("win_v", "*", "wins", r"<S> <ADV><WC5>(?P<kw>" + WIN_KW + r")(?! (?:the race for|for|it for|number|on debut|"
                           r"last))(?= )"),
    ("win_his", "*", "wins", r"<S> (?:(?:[a-z0-9]+|,) ){0,8}?(?P<kw>gets|takes|scores|lands|records|notches) (?:his|her|"
                             r"their) (?:[a-z]+ )?win(?! number)(?= )"),
    ("win_n", "*", "wins", r"<SC> <ADV>(?:the )?(?P<kw>winner)(?= )"),
    ("win_k", "*", "wins", r"(?:^ |, |and )(?P<kw>the winner|winner|first past the post) (?:is |was |, |it is |"
                           r"its )?<HS>"),
    ("beats", "*", "wins", r"<S> <ADV>(?P<kw>beats|beat|beaten|has beaten|defeats|has beat) (?:<O>|U |them |the "
                           r"rest |the field )"),
    ("win_k2", "*", "wins", r"(?:is |was )?(?P<kw>defeated by|beaten by|beaten home by) <HS>"),
    # finishing-position wording also ends the running phase ("Khan Max will be second", "Kara K was second")
    ("fincue_s", "*", "finish_rank", r"<SC> <ADV>(?:will be |was |has to settle for |had to settle for |settles for |"
                                     r"could only manage |ran on for |runs on for |got up for |gets up for |rallied "
                                     r"for |rallies for |held on for |holds on for |hangs on for |hung on for |stayed "
                                     r"on for |stays on for |finished |finishes |came home |comes home )(?:in )?<OB>"
                                     r"(?P<kw><ORD>)<OG>"),
    ("fincue_k", "*", "finish_rank", r"(?:^ |, |and )<OB>(?P<kw><ORD>)<OG>(?: place)? (?:went to|has gone to|was|will "
                                     r"be) (?:the )?<HS>"),
    # post-finish only
    ("win_its", "F", "wins", r"^ (?:and |so |yes )?(?P<kw>it is|its) <HS>"),
    ("win_by", "F", "wins", r"^ <HS> (?P<kw>by) <M>"),
    ("fin_s", "F", "finish_rank", r"<S> <ADV><WR4>(?:in |into |for |up for |up into |home in |came in |comes in |"
                                  r"finished |finishes |ran |runs |gets |got |takes |took |snatches |grabs |holds |"
                                  r"held |could only manage |only manage |manages |managed |was |is |)"
                                  r"<OB>(?P<kw><ORD>)<OG>(?: place| placing| spot)?"),
    ("fin_k", "F", "finish_rank", r"<OB>(?P<kw><ORD>)<OG>(?: place| placing| position| spot)? (?:, )?<NOORD>{0,4}?"
                                  r"(?:is|was|goes to|went to|has gone to|its|it is) (?:still |now |)(?:the )?<HS>"),
    ("fin_k2", "F", "finish_rank", r"(?:^ |, |and )(?:coming home in |home in |in )?<OB>(?P<kw><ORD>)<OG>(?: place)? "
                                   r"(?:close |narrowly |)(?:, )?(?:<NUM>)?<HS>"),
    ("pair_f", "F", "finish_pair", r"<HS> (?:, and |, |and )(?P<s2>H\d+) (?:L )?(?:are |were |)(?:in |)(?P<kw><ORD> and "
                                   r"<ORD2>)(?= )"),
    ("fin_from", "F", "finish_rank2", r"<S> <ADV>(?:wins|won|to win|win|beats|beat|has beaten|hes beaten)(?: it| "
                                      r"the race)?(?: by)? <M>?(?P<kw>from|over) <O>"),
    ("fin_from2", "F", "finish_rank2", r"^ <S> <M>?(?P<kw>from) <O>"),
]


KW_FIRST_SUFFIX = {"k", "k2", "k3", "k4"}


def _compile(pat):
    for k, v in MACROS.items():
        pat = pat.replace(k, v)
    return re.compile(pat)


COMPILED = [(name, ph, pred, _compile(p)) for name, ph, pred, p in RULES]

# ---------------------------------------------------------------- v3: model-style phrasing (opt-in, --version v3)
# v2 (default) never sees these rules, so its output stays byte-identical.
RANK_FILLER_V3 = ("tracks|tracking|tracked|advances|advancing|advanced|moves|moving|moved|continues|continuing|slots|"
                  "slotting|settles|races|stays|staying|remains|remaining|chases|chasing|sticks|sticking|improves|"
                  "improving|goes|going|along")
MACROS["<WR5>"] = MACROS["<WR4>"].replace("(?:(?:is|was|", "(?:(?:" + RANK_FILLER_V3 + "|is|was|", 1)
assert MACROS["<WR5>"] != MACROS["<WR4>"]
RULES_V3 = [
    # leads: "clear" without is/goes, "lead / advantage / margin" after a verb, words before "in front", "commands"
    ("lead_clear3", "R", "leads", r"<S> <ADV>(?:(?:well|still|now|already|sailing|drawing|going|pulling|pulls|kicking|"
                                  r"further|right) )*<M>?(?P<kw>clear)(?! (?:run|runs|passage|path|air|view|sight|"
                                  r"favou?rite|of trouble|of traffic|of the gates?|of the start|of H\d|round)\b)(?= )"),
    ("lead_noun3", "R", "leads", r"<S> <ADV><WN2>(?:to )?(?P<kw>(?:maintains|maintaining|maintained|holds|holding|held|"
                                 r"keeps|keeping|kept|extends|extending|extended|stretches|stretching|widens|widening|"
                                 r"retains|retaining|takes|taking|take|took|grabs|grabbed|snatches|has|have|with) "
                                 r"(?:(?:a|the|her|his|its|their|clear|strong|comfortable|commanding|narrow|big|healthy|"
                                 r"solid|firm|handy|good|useful|decent|sizeable|growing) )*(?:lead|advantage|margin))"
                                 r"(?! for)(?= )"),
    ("lead_front3", "R", "leads", r"<S> <ADV>(?:(?:comfortable|comfortably|alone|all|well|clear|sway|holding|holds|"
                                  r"pulling|further|away|right|firmly|still|now|out|cruising|sailing|strong|strongly|"
                                  r"safely|easily|nicely|clearly|stays|remains|going|very|bowling|along|travelling|"
                                  r"traveling|powering|kicking|on|is) ){1,4}?(?P<kw>in front|out front|out in front|"
                                  r"up front|in the lead)(?! of)(?= )"),
    # implied leader wording, kept only while every gold set stays at precision 1.0
    ("lead_imp3", "R", "leads", r"<S> <ADV>(?P<kw>widens the gap|widening the gap|dominating (?:this|the) race|dominates "
                                r"(?:this|the) race|(?:well |firmly |)in control|stretches out|powers on alone|powering "
                                r"on alone)(?= )"),
    ("lead_cmd3", "R", "leads", r"<S> <ADV>(?P<kw>(?:commands|commanding|controls|controlling|dominates) (?:the race|"
                                r"the field|proceedings|things)|in complete command|in full command|in control of the "
                                r"race)(?= )"),
    # wins: "victory", "all alone at the post", "clear as they cross the line"; "on her way to victory" is hedged
    ("win_victory3", "*", "wins", r"<S> <ADV><WN3>(?P<kw>(?:cruises|cruising|romps|romping|sails|sailing|races|storms|"
                                  r"storming|gallops|goes|going|coasts|coasting|powers|powering|runs|bolts|strides|"
                                  r"canters) (?:on |away |home |)to (?:a|an|the) (?:[a-z]+ )?(?:victory|win|success|"
                                  r"triumph)|takes (?:the )?victory|claims (?:the |a )?(?:[a-z]+ )?victory|records "
                                  r"(?:a |the )?(?:[a-z]+ )?victory|seals (?:the |a )?(?:[a-z]+ )?victory)(?= )"),
    ("win_way3", "*", "wins", r"<S> <ADV>(?:well )?(?P<kw>on (?:her|his|its|their) way to (?:a |an |the )?(?:[a-z]+ )?"
                              r"(?:victory|win|success))(?= )"),
    ("win_alone3", "*", "wins", r"<S> <ADV>(?P<kw>(?:all )?alone (?:at|past|across|over) the (?:post|finish|line|"
                                r"winning post|wire))(?= )"),
    ("win_cross3", "*", "wins", r"<S> <ADV>(?:well )?clear (?P<kw>as they cross the line|as (?:she|he|it) crosses the "
                                r"line|crossing the line|across the line|past the post)(?= )"),
    # rank: more filler verbs before the ordinal ("tracks in second place", "advances into second")
    ("rank_s3", "R", "rank", r"<S> <ADV><WR5>(?:in |into |at |to |up to |back to |back in |down to |back into |"
                             r"up into |)<OB>(?<! outside )(?<! inside )(?P<kw><ORD>)<OG>(?: place| placing| position| "
                             r"spot)?"),
    # ahead_of / gaining
    ("ahead_with3", "R", "ahead_of", r"<S> (?:[a-z]+ ){0,4}?, with <O> (?:right |just |close |sitting |tucked in |)"
                                     r"(?P<kw>behind|in behind|on (?:his|her|its) heels|in tow)(?= )"),
    ("ahead_from3", "R", "ahead_of", r"<S> <ADV>(?:well |still |)(?P<kw>clear from|clear away from) <O>"),
    ("gain_chase3", "R", "gaining", r"<S> <ADV>(?P<kw>(?:advances|advancing|moves up|moving up|rushes up|surges|"
                                    r"surging|closes|charges) (?:up )?to (?:chase|challenge|go after|take on|join|press)|"
                                    r"(?:advances|advancing)(?= (?:into|to|up)))(?= )"),
]
FORCE_HEDGE = {"win_way3"}  # a prediction ("well on her way to victory")
COMPILED_V3 = COMPILED + [(name, ph, pred, _compile(p)) for name, ph, pred, p in RULES_V3]
RULESETS = {"v2": COMPILED, "v3": COMPILED_V3}

# ---------------------------------------------------------------- v3.1: v3 after the adversarial review (opt-in)
# v3.1 = v2 rules + the rules below (v3 rules are not part of it). Names end in "31".
MACROS["<ADV31>"] = MACROS["<ADV>"].replace("was|", "").replace("|had|", "|").replace("|been|", "|")
assert "was" not in MACROS["<ADV31>"].split("|")
MACROS["<SNR>"] = r"(?P<s>H\d+|P|U|L)"  # subject without a following who/which clause
_ORDS = "|".join(ORDS)
# "in <ordinal>" within the next five words: "well clear of the rest in second" is a rank, not the lead
MACROS["<NOT_IN_ORD>"] = r"(?!(?: [a-z]+){0,5} in (?:" + _ORDS + r")\b)"
RANK_FILLER_V31 = ("tracks|tracking|tracked|advances|advancing|advanced|moves|moving|moved|continues|continuing|slots|"
                   "slotting|settles|races|stays|staying|remains|remaining|sticks|sticking|improves|improving|goes|"
                   "going|along")  # no chases/chasing: "chasing third spot" is not third
MACROS["<WR6>"] = MACROS["<WR4>"].replace("(?:(?:is|was|", "(?:(?:" + RANK_FILLER_V31 + "|is|was|", 1)
WIN_VERBS31 = r"(?:cruises|romps|sails|storms|gallops|goes|coasts|powers|runs|bolts|strides|canters|races)"
WIN_PROG31 = (r"(?:cruising|romping|sailing|storming|galloping|going|coasting|powering|running|bolting|striding|"
              r"cantering|racing|heading|bowling)")
WIN_NOUN31 = r"(?:a |an |the |)(?:[a-z]+ )?(?:victory|win|success|triumph)(?! (?:line|lane|post|number|streak|double))"
RULES_V31 = [
    ("lead_clear31", "R", "leads", r"<SNR> <ADV31>(?:(?:well|still|now|already|sailing|drawing|going|pulling|pulls|"
                                   r"kicking|further|right) )*<M>?(?<! to )(?<! will )(?P<kw>clear)(?! (?:run|runs|"
                                   r"running|passage|path|air|view|sight|favou?rite|of trouble|of traffic|of the gates?|"
                                   r"of the start|round|last|them|him|her|on the (?:outside|inside|outer|inner|rail|"
                                   r"fence)|(?:in )?(?:" + _ORDS + r")|H\d)\b)<NOT_IN_ORD>(?= )"),
    # "leads inside the final furlong / past the post / through the turn" (v2's lead_v stops at these words)
    ("lead_v31", "R", "leads", r"<SNR> <ADV31><WN2>(?P<kw>leads|leading)(?= (?:inside|past|through|towards?|along|"
                               r"after|under|approaching|well|easily|comfortably|out)\b)<NOT_IN_ORD>"),
    ("lead_noun31", "R", "leads", r"<SNR> <ADV31><WN2>(?:to )?(?P<kw>(?:(?:maintains|maintaining|maintained|holds|"
                                  r"holding|held|keeps|keeping|kept|extends|extending|extended|stretches|stretching|"
                                  r"widens|widening|retains|retaining|grabs|grabbed|snatches|has|have) (?:(?:a|the|her|"
                                  r"his|its|their|clear|strong|comfortable|commanding|narrow|big|healthy|solid|firm|"
                                  r"handy|good|useful|decent|sizeable|growing) )*|(?:takes|taking|take|took|with) "
                                  r"(?:(?:the|her|his|its|their|clear|strong|commanding|narrow|big|healthy|firm) )*)"
                                  r"(?:lead|advantage|margin))(?! (?:from|off|behind|pony|horse|group|pack|role|in "
                                  r"(?:his|her|its) sights|to (?:make up|find|close|overcome|recover|peg|claw|reel)|at "
                                  r"the weights|on ratings|on paper|in this field|in the betting|on the card|on form|for)"
                                  r"\b)<NOT_IN_ORD>(?= )"),
    ("lead_front31", "R", "leads", r"<SNR> <ADV31>(?:(?:comfortable|comfortably|alone|all|well|clear|sway|holding|"
                                   r"holds|pulling|further|away|right|firmly|still|now|out|cruising|sailing|strong|"
                                   r"strongly|safely|easily|nicely|clearly|stays|remains|going|very|bowling|along|"
                                   r"travelling|traveling|powering|kicking|on|is) ){1,4}?(?P<kw>in front|out front|out "
                                   r"in front|up front|in the lead)(?! (?:of|group|bunch|pack|division)\b)<NOT_IN_ORD>(?= )"),
    ("lead_cmd31", "R", "leads", r"<SNR> <ADV31>(?P<kw>(?:commands|commanding|controls|controlling) (?:the race|the "
                                 r"field|proceedings|things)|in complete command|in full command|in control of the "
                                 r"race)(?! (?:card|on|in (?:her|his|its) last)\b)<NOT_IN_ORD>(?= )"),
    # implied leader wording, tightened: "stretches out" needs the lead noun, "in control" ends a clause
    ("lead_imp31", "R", "leads", r"<SNR> <ADV31>(?P<kw>(?:widens|widening) the gap(?! to)|(?:dominating|dominates) "
                                 r"(?:this|the) race(?!(?: [a-z]+){0,4} (?:card|starts|ratings|season|betting|trials?)\b)"
                                 r"|stretches out (?:the|her|his|its) (?:lead|advantage|margin)|(?:well |firmly |)in "
                                 r"control(?= (?:,|$))|powers on alone|powering on alone)<NOT_IN_ORD>(?= )"),
    # wins: present-tense verb phrase (does not end the running phase), progressive form = hedged
    ("win_victory31", "*", "wins", r"<SNR> <ADV31><WN3>(?P<kw>" + WIN_VERBS31 + r" (?:on |away |home |)to " + WIN_NOUN31
                                   + r"|takes (?:the )?victory|claims (?:the |a )?(?:[a-z]+ )?victory|seals (?:the |a )?"
                                   r"(?:[a-z]+ )?victory)(?= )"),
    ("win_prog31", "*", "wins", r"<SNR> <ADV31><WN3>(?P<kw>" + WIN_PROG31 + r" (?:on |away |home |)to " + WIN_NOUN31
                                + r")(?= )"),
    ("win_way31", "*", "wins", r"<SNR> <ADV31>(?:well )?(?P<kw>on (?:her|his|its|their) way to " + WIN_NOUN31 + r")(?= )"),
    ("win_alone31", "*", "wins", r"<SNR> <ADV31>(?P<kw>(?:all )?alone (?:at|past|across|over) the (?:post|finish|line|"
                                 r"winning post|wire))(?= )"),
    ("win_cross31", "*", "wins", r"<SNR> <ADV31>(?:well )?clear (?P<kw>as they cross the line|as (?:she|he|it) crosses "
                                 r"the line|crossing the line|across the line|past the post)(?= )"),
    ("rank_s31", "R", "rank", r"<S> <ADV><WR6>(?:in |into |at |to |up to |back to |back in |down to |back into |"
                              r"up into |)<OB>(?<! outside )(?<! inside )(?P<kw><ORD>)<OG>(?! (?:spot|gear)\b)(?: place|"
                              r" placing| position| spot)?"),
    # ahead_of: "with Y right behind" only at a clause end (not "behind the leader / behind Z")
    ("ahead_with31", "R", "ahead_of", r"<S> (?:[a-z]+ ){0,4}?, with <O> (?:right |just |close |sitting |tucked in |)"
                                      r"(?P<kw>behind|in behind|on (?:his|her|its) heels|in tow)(?= (?:,|$))"),
    ("ahead_from31", "R", "ahead_of", r"<S> <ADV31>(?:well |still |)(?P<kw>clear from|clear away from) <O>"),
    # gaining: "advances / moves up ... to chase Y"; bare "advances" only into a place, the lead or contention
    ("gain_chase31", "R", "gaining", r"<S> <ADV31>(?P<kw>(?:advances|advancing|moves up|moving up|rushes up|surges|"
                                     r"surging|closes|charges) (?:up )?to (?:chase|challenge|go after|take on|join|press)"
                                     r"|(?:advances|advancing) (?=(?:into|to|up to) (?:(?:" + _ORDS + r")\b|the lead|"
                                     r"contention)))"),
]
V31_RULES = {name for name, *_ in RULES_V31}
NO_SWITCH = {"win_victory31"}  # a pre-finish "victory" is not the finish
FORCE_HEDGE |= {"win_prog31", "win_way31"}  # "cruising to an easy victory", "on her way to victory"
V31_WIN_RULES = {"win_victory31", "win_prog31", "win_way31", "win_alone31", "win_cross31"}
# form, habit and first-pass talk anywhere in the sentence voids a v3.1 win claim
FORM_GUARD_V31 = re.compile(r" (?:last start|last starts|last time|last two|last three|last four|his last|her last|their "
                            r"last|its last|starts|this trip|over the trip|in (?:january|february|march|april|may|june|"
                            r"july|august|september|october|november|december)|career|this year|last year|at the turn|"
                            r"early|into the straight|previously|last week|last month|whenever|usually|often|always|in "
                            r"(?:her|his|its) trials|trials?|most of|first time|lap|circuit|to go|to run|derby|season)"
                            r"(?= )")
COMPILED_V31 = COMPILED + [(name, ph, pred, _compile(p)) for name, ph, pred, p in RULES_V31]
RULESETS["v3.1"] = COMPILED_V31
# v3.2: the v3.1 rules; every assertive win rule ends the running phase again (NO_SWITCH only applies to v3.1), and the
# running reading after the switch is attached to the v2-style claim (alt_predicate) or emitted as running_only
RULESETS["v3.2"] = COMPILED_V31

# ---------------------------------------------------------------- v3.3: the v3.1 rules after review round 2 (opt-in)
# Names end in "33". Changes: ordinal context beyond "in <ord>" voids a lead ("controls things from second", "command of
# second place", "battle for second", "minor placings", "the chasing group"); "<margin> of two lengths to make up";
# "clear of the kickback / dirt", "clear behind X"; habit words void a win; finish calls after the switch update
# switch_t_video; a phase-"*" win call never takes a running leads twin.
MACROS["<NOT_ORD_CTX>"] = (r"(?!(?: (?:[a-z0-9]+|H\d+)){0,6} (?:(?:in|for|from|of) (?:the )?(?:battle |fight |race )?"
                           r"(?:for )?(?:" + _ORDS + r")\b|minor plac\w+|(?<!clear )(?<!ahead )(?<!front )(?<!away )"
                           r"(?:in|of|with|among|amongst|at the head of|heads|heading|leads|leading) (?:the )?"
                           r"(?:chas\w+ (?:group|pack|bunch)|chasers)\b))")  # "clear of the chasing pack" stays a lead
RULES_V33 = []
for _name, _ph, _pred, _pat in RULES_V31:
    _pat = _pat.replace("<NOT_IN_ORD>", "<NOT_IN_ORD><NOT_ORD_CTX>")
    if _name == "lead_noun31":  # "has a margin of two lengths to make up on the leader"
        _pat = _pat.replace("<NOT_IN_ORD>", r"(?!(?: [a-z0-9]+){0,4} to (?:make up|find|close|overcome|recover|peg|"
                                            r"claw|reel))<NOT_IN_ORD>", 1)
    if _name == "lead_clear31":  # "stays clear of the kickback", "well clear behind Senna K"
        assert "of the start|" in _pat
        _pat = _pat.replace("of the start|", "of the start|of the kickback|of the dirt|behind|", 1)
    RULES_V33.append((_name[:-2] + "33", _ph, _pred, _pat))
V33_RULES = {name for name, *_ in RULES_V33}
FORCE_HEDGE |= {"win_prog33", "win_way33"}
V33_WIN_RULES = {"win_victory33", "win_prog33", "win_way33", "win_alone33", "win_cross33"}
FORM_GUARD_V33 = re.compile(FORM_GUARD_V31.pattern.replace(r"|derby|season)", r"|derby|season|normally|typically|"
                                                           r"generally|tends to|loves to|likes to|when (?:she|he|it|"
                                                           r"they))", 1))
assert FORM_GUARD_V33.pattern != FORM_GUARD_V31.pattern
V3X_RULES = V31_RULES | V33_RULES
COMPILED_V33 = COMPILED + [(name, ph, pred, _compile(p)) for name, ph, pred, p in RULES_V33]
RULESETS["v3.3"] = COMPILED_V33
PAST_WIN = re.compile(r"(?:won|has won|have won|had won|beat|beaten|has beaten|has beat|hes beaten|shes beaten)\b")
FORM_GUARD = re.compile(r" (?:last start|last starts|last time|last two|last three|last four|his last|her last|their "
                        r"last|its last|starts|this trip|over the trip|in (?:january|february|march|april|may|june|july|"
                        r"august|september|october|november|december)|career|this year|last year|at the turn|early|"
                        r"into the straight|previously|last week|last month)(?= )")
LEADER_GAIN = re.compile(r" (?:kicking on|kicks on|kicked on|lifts|has lifted|quickens|quickening|finds more)(?= )")
RX_ORD = _compile(r"<OB>(?P<kw><ORD>)<OG>")
RX_THEN_CAME = re.compile(r"(?:^ |, |and )(?:then came|then its|then it was) ((?:H\d+ (?:, |and |"
                          r", and |uh )?)+)")


# ---------------------------------------------------------------- tokens / sentences
def tokenize(words):
    toks = []
    words = list(words)
    for j, w in enumerate(words):
        raw = w["w"]
        nxt = words[j + 1]["w"] if j + 1 < len(words) else ""
        # "No. 5" / "# 5" / "#5" is a saddle number, not a sentence end or a correction
        if raw in {"No.", "no.", "NO.", "Nos.", "No", "no", "NO", "#"} and nxt[:1].isdigit():
            raw = "number"
        elif re.match(r"^#\d", raw):
            toks.append({"raw": "number", "t": float(w["t"]), "n": "number", "end": False, "comma": False})
            raw = raw[1:]
        n = N.norm(raw)
        if n in {"uh", "um", "er"} or (raw.startswith(">>") and not n):
            continue
        toks.append({"raw": raw, "t": float(w["t"]), "n": n,
                     "end": raw.rstrip('"\'').endswith((".", "?", "!")) or bool(w.get("eol")),
                     "comma": raw.rstrip('"\'').endswith((",", ";", ":"))})
    if toks:
        toks[-1]["end"] = True
    return toks


def lines_to_words(lines):
    """Line-level commentary -> word list: every word gets the line's t_video, each line ends a sentence."""
    words = []
    for ln in sorted(lines, key=lambda x: float(x["t_video"])):
        text = re.sub(r"\s*[\u2014\u2013]\s*", ", ", str(ln.get("text") or ""))  # em/en dash acts as a comma
        ws = text.split()
        for i, w in enumerate(ws):
            words.append({"t": float(ln["t_video"]), "w": w, "eol": i == len(ws) - 1})
    return words


def sentences(toks):
    out, cur = [], []
    for i, t in enumerate(toks):
        cur.append(i)
        if t["end"]:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


class Sentence:
    """Token codes for one sentence: words (norm), ',' and mention placeholders H<k> / P / U / L."""

    def __init__(self, idx, toks, mentions):
        self.toks = toks
        self.question = toks[idx[-1]]["raw"].rstrip('"\')').endswith("?")
        self.units = []  # (code, i0, i1, payload)
        ms = {m.i0: m for m in mentions if m.i0 in idx}
        i, last = idx[0], idx[-1]
        k = 0
        while i <= last:
            if i in ms:
                m = ms[i]
                j = m.i1
                # fold an appositive "(,) the (hot) favourite / the grey (,)" into the mention
                j = self._appositive(j, last)
                self.units.append((f"H{k}", i, j, m))
                k += 1
                if toks[j]["comma"] and j < last and j == m.i1:
                    self.units.append((",", j, j, None))
                i = j + 1
                continue
            t = toks[i]
            if t["n"]:
                if t["n"] in {"favourite", "favorite"} and self.units and self.units[-1][0] == "the" \
                        and not (i + 1 <= last and i + 1 in ms):
                    self.units[-1] = ("U", self.units[-1][1], i, None)
                else:
                    self.units.append((t["n"], i, i, None))
            if t["comma"] and i < last:
                self.units.append((",", i, i, None))
            i += 1
        self._lists()
        self._pronoun()

    def _appositive(self, j, last):
        toks = self.toks
        a = j + 1
        if a + 1 <= last and toks[a]["n"] == "the":
            for span in (1, 2):
                e = a + span
                if e <= last and toks[e]["n"] in {"favourite", "favorite", "grey", "gray"} and \
                        all(not toks[x]["end"] for x in range(j, e)):
                    return e
        return j

    def _lists(self):
        """'H , H , they're ...' / 'H and H both ...' -> one list subject L (used by gaining/fading only)."""
        codes = [u[0] for u in self.units]
        for p, c in enumerate(codes):
            if c not in {"theyre", "both"} and not (c == "they" and p + 1 < len(codes) and codes[p + 1] == "are"):
                continue
            q = p - 1
            if q >= 0 and codes[q] == ",":
                q -= 1
            members = []
            while q >= 0 and codes[q].startswith("H"):
                members.append((self.units[q][3].horse, self.units[q][1]))
                q -= 1
                if q >= 0 and codes[q] in {",", "and"}:
                    q -= 1
                else:
                    break
            if len({h for h, _ in members}) >= 2:
                u = self.units[p]
                first = {}
                for h, i in members:
                    first[h] = min(i, first.get(h, i))
                self.units[p] = ("L", u[1], u[2], sorted(first.items()))
                if c == "they":
                    self.units.pop(p + 1)
                return

    def _pronoun(self):
        if not self.units:
            return
        c0 = self.units[0][0]
        if c0 in PRONOUNS:
            u = self.units[0]
            self.units[0] = ("P", u[1], u[2], None)
            if c0 in {"hes", "shes"}:  # keep the verb: "he's followed by" -> "P is followed by"
                self.units.insert(1, ("is", u[1], u[2], None))
        elif c0 in SUBJLESS:
            self.units.insert(0, ("P", self.units[0][1], self.units[0][1] - 1, None))

    def string(self):
        codes = [u[0] for u in self.units]
        s = " " + " ".join(codes) + " "
        starts, pos = [], 1
        for c in codes:
            starts.append(pos)
            pos += len(c) + 1
        return s, starts

    def mentions(self):
        return [u[3] for u in self.units if u[0].startswith("H")]


def unit_at(starts, off):
    """Index of the unit whose code starts at or before char offset off."""
    lo = 0
    for k, s in enumerate(starts):
        if s <= off:
            lo = k
        else:
            break
    return lo


# ---------------------------------------------------------------- extraction
def extract_race(race_key, words, field, common, source="human_asr", list_order=False, version="v2",
                 post_switch=None):
    if post_switch is None:
        post_switch = version == "v3.1"  # truth-blind: keep the running reading after a phase switch
    alt_mode = version in {"v3.2", "v3.3"}  # v2-style claims after the switch + the running reading (alt / running_only)
    switch_t = None  # t_video of the claim that ended the running phase
    toks = tokenize(words)
    resolver = N.Resolver(field, common)
    mentions = resolver.find(toks, common)
    sents = [Sentence(idx, toks, mentions) for idx in sentences(toks)]
    claims, phase = [], "R"
    prev_subject = None  # (horse, t) of the last sentence that named exactly one horse
    pending_corr = False
    last_fin = None  # (k, t) of the last finish claim, for "then came" lists
    post_tok = None  # token index where the running phase ended
    for sent in sents:
        if not sent.units:
            continue
        s, starts = sent.string()
        ante = None
        if prev_subject and toks[sent.units[0][1]]["t"] - prev_subject[1] <= 8.0:
            ante = prev_subject[0]
        found = _match(sent, s, starts, toks, ante, RULESETS[version])
        # phase switch at the first assertive wins keyword
        win_pos = None
        if phase == "R":
            for c in found:
                if c["predicate"] in {"wins", "finish_rank"} and c["hedge"] == "assertive" and c["phase"] == "*" \
                        and not PAST_WIN.match(c["_kwtext"]) and (c["rule"] not in NO_SWITCH or version != "v3.1"):
                    win_pos = c["_kw"] if win_pos is None else min(win_pos, c["_kw"])
            if win_pos is not None:
                switch_t = min(c["t_video"] for c in found if c["_kw"] == win_pos and c["phase"] == "*")
        elif version == "v3.3":  # a later finish call ("clear as they cross the line") becomes the switch time
            calls = [c["t_video"] for c in found if c["predicate"] in {"wins", "finish_rank"} and c["phase"] == "*"
                     and c["hedge"] == "assertive" and not PAST_WIN.match(c["_kwtext"])]
            if calls:
                switch_t = min(calls)
        keep, running = [], []
        for c in found:
            if c["phase"] == "*":
                keep.append(c)
            elif phase == "R" and c["phase"] == "R" and (win_pos is None or c["_kw"] < win_pos):
                keep.append(c)
            elif (phase == "F" or (win_pos is not None and c["_kw"] > win_pos)) and c["phase"] == "F":
                keep.append(c)
            elif post_switch and c["phase"] == "R":  # v3.1: the running reading stays, tagged (truth-blind)
                c["post_switch"] = True
                keep.append(c)
            elif alt_mode and c["phase"] == "R":  # v3.2: the running reading, attached or tagged below
                running.append(c)
        if win_pos is not None:
            phase = "F"
            post_tok = sent.units[win_pos][1]
        # "then came A, B and C" after an explicit finishing position
        if phase == "F":
            keep += _then_came(sent, s, starts, toks, keep, last_fin)
        # corrections: a sentence that opens with "No," marks its own claims or, if it has none, the next one's
        corr_here = bool(CORRECTION.search(s))
        for c in keep:
            if corr_here or pending_corr:
                c["correction"] = True
        pending_corr = corr_here and not keep
        winners = {h for c in keep if c["predicate"] == "wins" and c["hedge"] == "assertive" for h in c["subject"]}
        keep = [c for c in keep if not (c["predicate"] == "leads" and set(c["subject"]) & winners)]
        # "It's X <other predicate>": "it's" introduces X for that statement, not as the leader
        # (a leader's own verbs, "kicking on", "lifts", "quickens", do not count against it)
        keep = [c for c in keep if not (c["rule"] == "lead_its" and any(
            d is not c and d["subject"] == c["subject"] and d["_kw"] > c["_kw"]
            and (d["predicate"] in {"rank", "last", "fading", "finish_rank"}
                 or d["predicate"] == "gaining" and not LEADER_GAIN.match(s[starts[d["_kw"]] - 1:]))
            for d in keep))]
        keep = _dedupe(keep)
        if version in {"v3.1", "v3.2", "v3.3"}:
            # a v3.1 lead is dropped when the sentence puts the same horse at rank >= 2 or last
            behind = {h for c in keep if c["predicate"] in {"rank", "last"} and (c["k"] or 2) >= 2
                      for h in c["subject"]}
            keep = [c for c in keep if not (c["rule"] in V3X_RULES and c["predicate"] == "leads"
                                            and set(c["subject"]) & behind)]
            # a v3.1 claim repeating another claim on an unresolved subject is dropped (v2 claims always stay)
            seen_u = set()
            for c in keep:
                if not c["subject"] and c["rule"] not in V3X_RULES:
                    seen_u.add((c["predicate"], c["k"], tuple(c["object"] or ())))
            keep = [c for c in keep if c["subject"] or c["rule"] not in V3X_RULES or not (
                (c["predicate"], c["k"], tuple(c["object"] or ())) in seen_u
                or seen_u.add((c["predicate"], c["k"], tuple(c["object"] or ()))))]
        elif version != "v2":  # v3 rules can repeat a v2 claim on an unresolved subject ("Goes clear"): keep one
            seen_u = set()
            keep = [c for c in keep if c["subject"] or not (
                (c["predicate"], c["k"], tuple(c["object"] or ())) in seen_u
                or seen_u.add((c["predicate"], c["k"], tuple(c["object"] or ()))))]
        if alt_mode and running:
            keep = _attach_running(keep, running, switch_t, version == "v3.3")
        marks = _marks(sent, s, starts, keep, toks) if phase == "F" else []
        if marks:
            end, k, t = max(marks)
            last_fin = (k, t, all(u[0] in GAP_OK for u in sent.units[end + 1:]))
        elif phase == "F" and sent.mentions():
            last_fin = None  # "Four away Eclipse Soda.": a horse placed without an ordinal breaks the count
        claims += [_finish(c, race_key, source) for c in keep]
        # "other" for named horses that carry no claim in this sentence
        used = {h for c in keep for h in c["subject"] + (c["object"] or [])}
        seen = set()
        for u in sent.units:
            if u[0].startswith("H") and u[3].horse not in used and u[3].horse not in seen:
                seen.add(u[3].horse)
                claims.append(_finish({"predicate": "other", "subject": [u[3].horse], "k": None, "object": None,
                                       "hedge": "assertive", "correction": False, "resolver": u[3].resolver,
                                       "t_video": toks[u[1]]["t"], "t_end": toks[u[2]]["t"],
                                       "text": " ".join(toks[x]["raw"] for x in range(u[1], u[2] + 1)),
                                       "rule": "mention"}, race_key, source))
        hs = {m.horse for m in sent.mentions()}
        if len(hs) == 1:
            prev_subject = (hs.pop(), toks[sent.units[-1][2]]["t"])
        elif len(hs) > 1:
            prev_subject = None
        elif ante is not None and sent.units[0][0] == "P":  # "She is by ... She leads ... Wins it."
            prev_subject = (ante, toks[sent.units[-1][2]]["t"])
    if list_order:
        claims += [_finish(c, race_key, source) for c in _list_order(sents, toks, post_tok)]
    claims.sort(key=lambda c: (c["t_video"], c["predicate"]))
    for n, c in enumerate(claims):
        c["claim_id"] = f"{race_key}-{n:03d}"
    return claims, {"tokens": len(toks), "mentions": len(mentions)}


def _attach_running(keep, running, switch_t, strict=False):
    """v3.2, after the phase switch: a running reading of the same horse and place goes onto the v2-style claim as
    alt_predicate ("Morning Bell second": finish_rank k=2, alt rank); any other running reading (leads, ahead_of,
    gaining ... that v2 drops) becomes its own claim with running_only. One claim per horse and relation."""
    running = _dedupe(running)
    behind = {h for c in running + keep if c["predicate"] in {"rank", "last", "finish_rank"} and (c["k"] or 2) >= 2
              for h in c["subject"]}
    running = [r for r in running if not (r["rule"] in V3X_RULES and r["predicate"] == "leads"
                                          and set(r["subject"]) & behind)]
    if strict:  # v3.3: a phase-"*" win call is the finish call itself; its horse's "clear / leads" is not a 2nd claim
        callers = {h for c in keep if c["predicate"] == "wins" and c["phase"] == "*" for h in c["subject"]}
        running = [r for r in running if not (r["predicate"] == "leads" and set(r["subject"]) & callers)]
    out = list(keep)
    keys = {(c["predicate"], tuple(c["subject"]), c["k"], tuple(c["object"] or ())) for c in keep}
    for r in running:
        twin = next((c for c in keep if c["subject"] == r["subject"] and r["subject"] and (
            (c["predicate"] == "finish_rank" and r["predicate"] == "rank" and c["k"] == r["k"])
            or (c["predicate"] == "wins" and r["predicate"] == "leads" and (not strict or c["phase"] == "F")))), None)
        if twin is not None:
            if "alt_predicate" not in twin:
                twin.update(alt_predicate=r["predicate"], post_switch=True, switch_t_video=switch_t)
            continue
        key = (r["predicate"], tuple(r["subject"]), r["k"], tuple(r["object"] or ()))
        if key in keys:
            continue
        keys.add(key)
        out.append(dict(r, post_switch=True, running_only=True, switch_t_video=switch_t))
    return out


def _match(sent, s, starts, toks, ante, rules=COMPILED):
    out = []
    units = sent.units
    # a keyword that opens a "keyword ... is <horse>" clause belongs to that horse, not to the one before it
    kw_first, paired = set(), set()
    for name, ph, pred, rx in rules:
        if name.split("_")[-1] in KW_FIRST_SUFFIX:
            for m in rx.finditer(s):
                kw_first |= set(range(unit_at(starts, m.start("kw")), unit_at(starts, m.start("s"))))
        if name.startswith("pair_"):  # both ordinals of "fourth and fifth" belong to the pair rule
            for m in rx.finditer(s):
                paired |= {unit_at(starts, m.start("ord")), unit_at(starts, m.start("ord2"))}
    for name, ph, pred, rx in rules:
        for m in rx.finditer(s):
            u_s = unit_at(starts, m.start("s"))
            code_s = units[u_s][0]
            if code_s == "L" and pred not in {"gaining", "fading"}:
                continue
            u_kw = unit_at(starts, m.start("kw"))
            if u_kw in kw_first and name.split("_")[-1] not in KW_FIRST_SUFFIX:
                continue
            if u_kw in paired and not name.startswith("pair_"):
                continue
            u_end = unit_at(starts, m.end() - 1)
            pre_kw = s[m.start():m.start("kw")]
            if NEGATION & set(pre_kw.split()):
                continue
            if pred in {"wins", "finish_rank", "finish_rank2", "finish_pair"}:
                after = " " + " ".join(u[0] for u in units[u_kw:u_kw + 8]) + " "
                if FORM_GUARD.search(after):
                    continue  # form or race-shape talk: "has won his last two starts", "was third at the turn"
                if name in V31_WIN_RULES and FORM_GUARD_V31.search(s):
                    continue  # v3.1: form / habit / first-pass words anywhere in the sentence
                if name in V33_WIN_RULES and FORM_GUARD_V33.search(s):
                    continue  # v3.3: the same plus habit words ("normally", "typically", "when she ...")
            if pred in {"last"} and m.group("kw") in {"at the back", "at the rear"} and \
                    re.search(r"H\d+ (?:, |and )" + re.escape(code_s) + " ", s):
                continue  # "A and B at the back": not a claim about the single last horse
            if name == "finnum_k2" and units[u_s][3].resolver != "number":
                continue
            if name == "beats" and (re.match(r" for " + MACROS["<ORD>"] + " ", s[m.end():])
                                    or re.search(r"for " + MACROS["<ORD>"] + " (?:, )?$", s[:m.start()])):
                continue  # "A beats B for third", "for third, A beats B"
            # subject
            if code_s.startswith("H"):
                subj, resolver = [units[u_s][3].horse], units[u_s][3].resolver
            elif code_s == "L":
                subj, resolver = [h for h, _ in units[u_s][3]], "name"
            elif code_s == "P" and ante is not None:
                subj, resolver = [ante], "pronoun"
            else:
                subj, resolver = [], "unresolved"
            if m.groupdict().get("num") and code_s.startswith("H"):
                w = m.group("num")
                if N.NUM_WORDS.get(w, int(w) if w.isdigit() else -1) != subj[0]:
                    continue
            obj = None
            if "o" in m.groupdict() and m.group("o"):
                u_o = unit_at(starts, m.start("o"))
                obj = [units[u_o][3].horse]
                if subj and obj[0] in subj:
                    continue
            k = None
            if "ord" in m.groupdict() and m.group("ord"):
                k = ORD_K[m.group("ord")]
            if "n" in m.groupdict() and m.group("n"):
                k = NUM_K[m.group("n")]
            p = pred
            if k is not None and p in {"rank", "finish_rank"} and code_s.startswith("H") \
                    and units[u_s][3].resolver == "number" and m.start("s") > m.start("kw"):
                p, ph = "finish_rank", "*"  # "Third is number nine Sing Sing Nash": result read-out
            if p == "finish_rank" and k == 1:
                p = "wins"
            if p == "rank" and k == 1:
                p = "leads"
            if p in {"rank", "finish_rank", "top_k"} and k is None:
                continue
            i0 = min(units[u_s][1], units[u_kw][1])
            i1 = units[u_end][2]
            ctx = " " + " ".join(u[0] for u in units[max(0, u_s - 3):min(len(units), u_end + 5)]) + " "
            hedge = "hedged" if HEDGE.search(ctx) or sent.question or CONDITIONAL.search(s) or name in FORCE_HEDGE \
                else "assertive"
            base = {"subject": subj, "resolver": resolver, "hedge": hedge, "correction": False,
                    "t_video": toks[max(0, i0)]["t"], "t_end": toks[i1]["t"],  # first word of the claim span
                    "text": " ".join(toks[x]["raw"] for x in range(max(0, i0), i1 + 1)),
                    "phase": ph, "rule": name, "_kw": u_kw, "_end": u_end, "_kwtext": m.group("kw")}
            if p in {"rank_pair", "finish_pair"}:  # "A and B fourth and fifth": ordinals in name order
                single = "rank" if p == "rank_pair" else "finish_rank"
                u2 = unit_at(starts, m.start("s2"))
                for unit, kk in ((units[u_s], ORD_K[m.group("ord")]), (units[u2], ORD_K[m.group("ord2")])):
                    q = single if kk != 1 else ("leads" if single == "rank" else "wins")
                    out.append(dict(base, predicate=q, k=None if kk == 1 else kk, subject=[unit[3].horse],
                                    resolver=unit[3].resolver, t_video=toks[unit[1]]["t"], object=None))
                continue
            if p == "finish_rank2":  # "A wins from B": A wins, B second
                out.append(dict(base, predicate="wins", k=None, object=None))
                t_o = toks[units[unit_at(starts, m.start("o"))][1]]["t"]
                out.append(dict(base, predicate="finish_rank", k=2, object=None, subject=obj,
                                resolver=units[unit_at(starts, m.start("o"))][3].resolver, t_video=t_o))
                continue
            if name == "beats":
                out.append(dict(base, predicate="wins", k=None, object=None))
                continue
            if code_s == "L":
                for h, i in units[u_s][3]:
                    out.append(dict(base, predicate=p, k=k, subject=[h], t_video=toks[i]["t"],
                                    object=obj if p in {"ahead_of", "lateral"} else None))
                continue
            out.append(dict(base, predicate=p, k=k, subject=subj,
                            object=obj if p in {"ahead_of", "lateral"} else None))
    return out


def _then_came(sent, s, starts, toks, keep, last_fin):
    """Post-finish 'then came A, B and C': positions continue from the last explicit finishing position."""
    out = []
    m = RX_THEN_CAME.search(s)
    if not m:
        return out
    u_then = unit_at(starts, m.start())
    marks = _marks(sent, s, starts, keep, toks)
    marks = [mk for mk in marks if mk[0] < u_then]
    base_k = None
    if marks:
        end, k = max(marks)[:2]
        # the list must follow the last finishing position directly ("Hard Kay third, then came ...")
        if all(u[0] in GAP_OK for u in sent.units[end + 1:u_then]):
            base_k = k
    elif last_fin is not None and last_fin[2] and toks[sent.units[0][1]]["t"] - last_fin[1] <= 6.0 \
            and all(u[0] in GAP_OK for u in sent.units[:u_then]):
        base_k = last_fin[0]
    if base_k is None:
        return out
    codes = re.findall(r"H\d+", m.group(1))
    hs = [sent.units[_unit_of_h(sent, c)][3] for c in codes]
    for n, men in enumerate(hs):
        u = _unit_of_h(sent, codes[n])
        out.append({"predicate": "finish_rank", "subject": [men.horse], "k": base_k + n + 1, "object": None,
                    "resolver": men.resolver, "hedge": "assertive", "correction": False,
                    "t_video": toks[sent.units[u][1]]["t"], "t_end": toks[sent.units[u][2]]["t"],
                    "text": " ".join(toks[x]["raw"] for x in range(sent.units[u][1], sent.units[u][2] + 1)),
                    "phase": "F", "rule": "then_came", "_kw": u, "_end": u})
    return out


GAP_OK = {",", "and", "place", "uh"}

# list_order: in-running calls "A, a length to B, two lengths C, then came D" -> ahead_of(A, B), (B, C), (C, D)
# front-to-back words only: "behind", "tracked", "trailed", "after", "follows" put the NEXT horse ahead, so they break
LO_ORDER = {"length", "lengths", "half", "neck", "necks", "head", "heads", "nose", "parts", "quarter", "quarters",
            "then", "came", "followed", "next", "back", "further", "away", "couple", "break", "gap", "clear"}
LO_NEUTRAL = {"the", "a", "an", "to", "is", "was", "its", "it", "by", "and", ",", "uh", "or", "about", "more", "another",
              "good", "long", "way", "little", "less", "just", "we", "find", "are", "then", "of", "on"} | set(N.NUM_WORDS) \
    | {str(i) for i in range(1, 30)}
LO_MAX_GAP_WORDS, LO_MAX_GAP_S = 10, 6.0
LO_LEVEL_AFTER = re.compile(r" (?:at the (?:back|rear|tail)|the (?:two|three|pair)|both|together|abreast|level|in company|"
                            r"side by side|in a line|upsides|alongside)(?= )")  # "A and B, the two winds at the back"


def _list_order(sents, toks, post_tok):
    """Consecutive horses of one front-to-back call. A gap qualifies when it holds only margin / sequence words
    (at least one of them, or a bare list comma inside a call already running) and nothing lateral or new."""
    seq = []  # flattened units of the running phase, with sentence ends
    for sent in sents:
        for u in sent.units:
            if post_tok is not None and u[1] >= post_tok:
                break
            seq.append(u)
        else:
            seq.append(("<END>", None, None, None))
            continue
        break
    marks = [k for k, u in enumerate(seq) if u[0].startswith("H")]
    links = []  # (a, b, kind) between consecutive mention positions
    for a, b in zip(marks, marks[1:]):
        ma, mb = seq[a][3], seq[b][3]
        gap = [u[0] for u in seq[a + 1:b] if u[0] != "<END>"]
        words = [g for g in gap if g not in {",", "P", "U"}]
        dt = toks[seq[b][1]]["t"] - toks[seq[a][2]]["t"]
        if ma.horse == mb.horse:
            links.append((a, b, "same"))
        elif dt > LO_MAX_GAP_S or len(words) > LO_MAX_GAP_WORDS or any(g in {"P", "U", "L"} for g in gap) \
                or not all(w in LO_ORDER or w in LO_NEUTRAL for w in words):
            links.append((a, b, "break"))
        elif any(w in LO_ORDER for w in words):
            links.append((a, b, "order"))
        elif "<END>" in [u[0] for u in seq[a + 1:b]] or \
                LO_LEVEL_AFTER.search(" " + " ".join(u[0] for u in seq[b + 1:b + 7]) + " "):
            links.append((a, b, "break"))  # bare list items do not cross a sentence end or form a level group
        else:
            links.append((a, b, "list"))  # only commas / "and": order only inside a running call
    out, chain = [], []
    for a, b, kind in links + [(None, None, "break")]:
        if kind == "order" or (kind == "list" and chain):
            chain.append((a, b))
            continue
        if kind == "same":
            continue
        if len(chain) >= 2:  # at least three horses in the call
            for x, y in chain:
                mx, my = seq[x][3], seq[y][3]
                out.append({"predicate": "ahead_of", "subject": [mx.horse], "k": None, "object": [my.horse],
                            "hedge": "assertive", "correction": False, "resolver": mx.resolver,
                            "t_video": toks[seq[y][1]]["t"], "t_end": toks[seq[y][2]]["t"],
                            "text": " ".join(toks[i]["raw"] for i in range(seq[x][1], seq[y][2] + 1)),
                            "rule": "list_order"})
        chain = []
    return out


def _marks(sent, s, starts, keep, toks):
    """(end unit, finishing position, time) of every finishing statement in the sentence, resolved or not."""
    out = [(c["_end"], 1 if c["predicate"] == "wins" else c["k"], c["t_video"]) for c in keep
           if c["predicate"] in {"wins", "finish_rank"} and "_end" in c]
    for o in RX_ORD.finditer(s):
        u = unit_at(starts, o.start("ord"))
        out.append((u, ORD_K[o.group("ord")], toks[sent.units[u][1]]["t"]))
    return out


def _unit_of_h(sent, code):
    for k, u in enumerate(sent.units):
        if u[0] == code:
            return k
    raise KeyError(code)


def _dedupe(cs):
    seen, out = set(), []
    for c in sorted(cs, key=lambda c: c["t_video"]):
        key = (c["predicate"], tuple(c["subject"]), c["k"], tuple(c["object"] or ()))
        if key in seen and c["subject"]:
            continue
        seen.add(key)
        out.append(c)
    return out


def _finish(c, race_key, source):
    return {"race_key": race_key, "source": source, "t_video": round(c["t_video"], 3),
            "t_end": round(max(c["t_end"], c["t_video"]), 3), "text": c["text"], "subject": c["subject"],
            "predicate": c["predicate"], "k": c["k"], "object": c["object"], "hedge": c["hedge"],
            "correction": c["correction"], "resolver": c["resolver"] if c["subject"] else "unresolved",
            "rule": c["rule"], **({"post_switch": True} if c.get("post_switch") else {}),
            **({"running_only": True} if c.get("running_only") else {}),
            **({"alt_predicate": c["alt_predicate"]} if c.get("alt_predicate") else {}),
            **({"switch_t_video": round(c["switch_t_video"], 3)} if c.get("switch_t_video") is not None else {})}


# ---------------------------------------------------------------- CLI
def build_common(fields, vids):
    texts = {}
    for rk in fields:
        if rk in vids and (N.ROOT / f"data/interim/captions/{vids[rk]}.words.json").exists():
            texts[rk] = [t["n"] for t in tokenize(N.load_words(vids[rk]))]
    return N.common_tokens(texts, fields)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None, help="claims JSONL (default for ASR: data/processed/claims/human_asr.jsonl)")
    ap.add_argument("--races", nargs="*", help="race keys (default: every race in runners.csv with captions)")
    ap.add_argument("--source", default="human_asr", help="source label for ASR input")
    ap.add_argument("--lines", nargs="+", help="line-level commentary JSONL files instead of ASR captions")
    ap.add_argument("--list-order", action="store_true", help="also emit in-running list_order ahead_of pairs")
    ap.add_argument("--version", choices=sorted(RULESETS), default="v2",
                    help="rule set: v2 (frozen default), v3 / v3.1 / v3.2 (superseded), v3.3 (v2 + reviewed model-style "
                         "phrasing; running reading after the finish call kept as alt_predicate / running_only)")
    ap.add_argument("--no-post-switch", action="store_true",
                    help="debug, v3.1 only: drop the post_switch claims (no effect on other versions)")
    a = ap.parse_args()
    fields, vids = N.load_fields(), N.load_video_ids()
    common = build_common(fields, vids)
    if a.lines:
        if not a.out:
            ap.error("--out is required with --lines")
        return main_lines(a, fields, common)
    out = a.out or str(N.ROOT / "data/processed/claims/human_asr.jsonl")
    races = a.races or sorted(rk for rk in fields if rk in vids and
                              (N.ROOT / f"data/interim/captions/{vids[rk]}.words.json").exists())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w") as f:
        for rk in races:
            claims, info = extract_race(rk, N.load_words(vids[rk]), fields[rk], common, a.source, a.list_order,
                                        a.version, False if a.no_post_switch else None)
            for c in claims:
                f.write(json.dumps(c) + "\n")
            n += len(claims)
            print(f"{rk} tokens={info['tokens']} mentions={info['mentions']} claims={len(claims)}")
    print(f"wrote {n} claims for {len(races)} races -> {out}")


def main_lines(a, fields, common):
    groups = {}
    for path in a.lines:
        for x in Path(path).read_text().splitlines():
            if x.strip():
                ln = json.loads(x)
                groups.setdefault((ln["race_key"], ln["source"]), []).append(ln)
    multi_source = len({src for _, src in groups}) > 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out, "w") as f:
        for (rk, src), lines in sorted(groups.items()):
            if a.races and rk not in a.races:
                continue
            if rk not in fields:
                print(f"skip {rk} ({src}): race not in runners.csv")
                continue
            claims, info = extract_race(rk, lines_to_words(lines), fields[rk], common, src, a.list_order, a.version,
                                        False if a.no_post_switch else None)
            for c in claims:
                c["t_end"] = c["t_video"]  # no word timings inside a line
                if multi_source:
                    c["claim_id"] = f"{src}:{c['claim_id']}"
                f.write(json.dumps(c) + "\n")
            n += len(claims)
            print(f"{rk} {src} lines={len(lines)} mentions={info['mentions']} claims={len(claims)}")
    print(f"wrote {n} claims for {len(groups)} race/source groups -> {a.out}")


if __name__ == "__main__":
    main()
