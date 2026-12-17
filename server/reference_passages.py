"""Neutral reference text: ordinary assistant replies across registers and topics.

The mean activation of these replies (decoded as responses, under the chat template) stands for
"ordinary text" at a layer: a steering vector is the highlight minus that mean (see
Runtime.reference and steering.compute_steering_vector), and calibration.py measures how much
steering disturbs them. Written independently of this code and of the style pairs it is tested
with, in four registers of five: expository, instructional, narrative and conversational.
"""

# (prompt, reply)
REFERENCE_PASSAGES = (
    # expository
    (
        "Why does ice float on water instead of sinking to the bottom?",
        "Ice floats because it is less dense than liquid water, which is unusual for a solid. In "
        "most substances, molecules pack more tightly when they freeze. Water behaves differently"
        " because of hydrogen bonding. As water cools below about 4 degrees Celsius, its "
        "molecules begin arranging themselves into an open, hexagonal lattice held together by "
        "hydrogen bonds. This structure keeps the molecules farther apart than they are in the "
        "liquid state, so a given mass of ice takes up roughly 9 percent more volume. Since ice "
        "is lighter per unit of volume, buoyancy pushes it up and it floats.\n"
        "\n"
        "This property matters a great deal in nature. Because ice forms on the surface of lakes "
        "and ponds, it insulates the water below, allowing fish and other organisms to survive "
        "through the winter.",
    ),
    (
        "How does inflation actually make my savings worth less over time?",
        "Inflation is a general rise in prices across the economy, and it reduces what each "
        "dollar can buy. If your savings sit in an account that pays little or no interest, the "
        "number in the account stays the same, but the amount of goods and services it can "
        "purchase shrinks. If prices rise 3 percent in a year, something that cost 100 dollars "
        "last year now costs 103. Your 100 dollars no longer covers it.\n"
        "\n"
        "What matters is the real return, which is your interest rate minus the inflation rate. "
        "If your savings account pays 1 percent while inflation runs at 3 percent, you are losing"
        " about 2 percent of purchasing power each year. This is why people move long-term "
        "savings into investments such as bonds, stocks or inflation-protected securities, which "
        "have historically tended to outpace inflation.",
    ),
    (
        "Why did the Roman Empire split into eastern and western halves?",
        "The division grew out of practical problems with governing such a large territory. By "
        "the third century, the empire stretched from Britain to Mesopotamia, and a single ruler "
        "struggled to respond to threats on several frontiers at once. Communication was slow, "
        "and rival generals often seized power in distant provinces. To address this, Emperor "
        "Diocletian in the late 200s divided administration among several co-rulers, with "
        "separate courts in the east and west.\n"
        "\n"
        "The arrangement shifted over the following century, but the split became permanent after"
        " the death of Theodosius I in 395, when the empire passed to his two sons. The two "
        "halves differed in character. The east was wealthier, more urban and largely Greek-"
        "speaking, while the west was more rural and Latin-speaking. These differences help "
        "explain why the east outlasted the west by nearly a thousand years.",
    ),
    (
        "How do vaccines teach the immune system to fight off a disease?",
        "A vaccine works by giving your immune system a safe preview of a pathogen so it can "
        "prepare a response before a real infection happens. Most vaccines contain a weakened or "
        "inactivated form of a virus or bacterium, a piece of it such as a surface protein, or "
        "instructions that let your cells make that protein briefly.\n"
        "\n"
        "When the immune system encounters these components, it treats them as foreign. B cells "
        "produce antibodies that bind to the specific proteins, and T cells learn to recognize "
        "and destroy infected cells. Some of these cells then remain in the body as memory cells."
        " If you are later exposed to the actual pathogen, the memory cells recognize it quickly "
        "and launch a stronger, faster response, often stopping the infection before you get "
        "sick.",
    ),
    (
        "Why are there deserts along the west coasts of places like Chile and Namibia?",
        "Coastal deserts such as the Atacama in Chile and the Namib in southwestern Africa form "
        "because of a combination of global air circulation and cold ocean currents. Both sit "
        "near 20 to 30 degrees latitude, a zone where air that rose near the equator sinks back "
        "toward the surface. Sinking air warms and dries out, which discourages cloud formation "
        "and rain.\n"
        "\n"
        "Along the western coasts of these continents, cold currents flow toward the equator from"
        " polar regions. The cold water chills the air just above it, creating a stable layer "
        "that resists rising. Since rain usually requires air to rise and cool, very little "
        "precipitation falls. Fog is common, but it rarely turns into rain. In Chile, the Andes "
        "also block moist air from the east, helping make the Atacama one of the driest places on"
        " Earth.",
    ),
    # instructional
    (
        "How do I cook rice on the stove so it doesn't turn out mushy?",
        "Start by rinsing one cup of long-grain white rice in a strainer under cold water until "
        "the water runs clear. This removes surface starch that makes grains stick together. Put "
        "the rice in a saucepan with one and a half cups of water and a pinch of salt, then bring"
        " it to a boil over medium-high heat. As soon as it boils, stir once, cover the pan with "
        "a tight lid, and turn the heat down to low.\n"
        "\n"
        "Let it simmer for about 15 to 18 minutes without lifting the lid, since escaping steam "
        "affects the cooking. When the time is up, take the pan off the heat and leave it covered"
        " for another 5 to 10 minutes. Then fluff the rice with a fork. If it still turns out "
        "soft, try using slightly less water next time.",
    ),
    (
        "What's the best way to unclog a slow bathroom sink drain?",
        "A slow bathroom sink is usually caused by hair and soap residue collecting near the "
        "stopper. Start by removing the stopper. On many sinks you can lift it straight out, "
        "while others require you to unscrew a small nut on the pivot rod under the basin and "
        "pull the rod back. Clean the stopper, then use a plastic drain cleaning tool or a bent "
        "wire to pull out debris from the drain.\n"
        "\n"
        "If the water is still slow to drain, pour in half a cup of baking soda followed by a cup"
        " of vinegar, wait fifteen minutes, and flush with hot water. A plunger can also help if "
        "you cover the overflow hole with a wet cloth first. If none of this works, the clog may "
        "be in the trap below the sink, which can be removed and cleaned out.",
    ),
    (
        "How much should I keep in an emergency fund, and where should I keep it?",
        "A common guideline is to save three to six months of essential living expenses. Add up "
        "what you need to cover rent or mortgage, utilities, groceries, insurance, "
        "transportation, and minimum debt payments, then multiply that monthly total. If your "
        "income is irregular, you support others, or your job would be hard to replace, aiming "
        "closer to six months makes sense. If you are starting out, a smaller first goal of one "
        "thousand dollars or one month of expenses is useful.\n"
        "\n"
        "Keep the money somewhere safe and easy to reach, but separate from your everyday "
        "checking account so you are less tempted to spend it. A high-yield savings account at an"
        " insured bank is a good choice for most people. Avoid putting emergency savings in "
        "stocks, since you may need the money at a time when the market is down.",
    ),
    (
        "How should I start running if I haven't exercised in years?",
        "The safest approach is to build up gradually with a mix of walking and running. For the "
        "first couple of weeks, try three sessions a week where you alternate one minute of easy "
        "jogging with two minutes of walking, repeated for about 20 to 25 minutes. Over the "
        "following weeks, slowly lengthen the running intervals and shorten the walking ones. A "
        "common rule is to increase your total weekly time or distance by no more than about ten "
        "percent.\n"
        "\n"
        "Keep the pace slow enough that you could hold a conversation. Take a rest day between "
        "runs at first so your joints and muscles have time to adapt. A decent pair of running "
        "shoes that fit well is worth the cost. If you have any heart, joint, or other health "
        "concerns, check with your doctor before starting.",
    ),
    (
        "What should I think about when planning a week-long trip abroad?",
        "Start with the basics a few months ahead. Check that your passport is valid for at least"
        " six months beyond your return date, and look up whether your destination requires a "
        "visa or an entry form. Once your dates are set, book flights and accommodation, keeping "
        "in mind that prices tend to rise closer to departure. For a week, it works better to "
        "choose one or two bases rather than moving every night.\n"
        "\n"
        "Next, think about money and communication. Let your bank know you will be traveling, "
        "find out whether your cards charge foreign transaction fees, and decide whether you will"
        " use an international phone plan or a local SIM card. Travel insurance is worth "
        "considering, especially for medical costs. Finally, plan an outline of what you want to "
        "see each day, but leave free time for rest and spontaneous plans.",
    ),
    # narrative
    (
        "Write a short story about someone who misses their morning bus.",
        "Daniel left his apartment two minutes later than usual because he could not find his "
        "keys. By the time he reached the corner, the number 12 bus was already pulling away from"
        " the stop. He checked the schedule on his phone and saw that the next one would come in "
        "fifteen minutes. Instead of waiting, he decided to walk to the train station, which was "
        "about twenty minutes away.\n"
        "\n"
        "On the way, he passed a bakery he had never noticed before and bought a coffee and a "
        "muffin. The walk was cool and quiet, and he arrived at work only five minutes late. His "
        "manager did not mention it. The next morning, Daniel left early on purpose and walked "
        "the same route again.",
    ),
    (
        "Can you describe a small neighborhood hardware store?",
        "The hardware store on Elm Street is a narrow shop with a glass door and a bell that "
        "rings when customers come in. Just inside, there is a counter with a cash register, a "
        "rack of keys, and a small machine for cutting copies. The aisles are close together, and"
        " the shelves reach almost to the ceiling. One aisle holds screws, nails, and bolts in "
        "labeled plastic bins. Another has paint, brushes, and rollers, along with a stack of "
        "color cards.\n"
        "\n"
        "Near the back, there are garden tools, hoses, and bags of potting soil. The lighting is "
        "bright, and the floor is plain gray tile. The owner usually stands behind the counter "
        "and can tell customers where almost anything is without looking it up.",
    ),
    (
        "Write a short first-person anecdote about cooking dinner for your family for the first time.",
        "The first time I cooked dinner for my whole family, I chose a simple pasta dish with "
        "tomato sauce and a green salad. I had watched my father make it many times, so I assumed"
        " it would be easy. I started the sauce early, but I forgot to salt the water for the "
        "pasta, and I cooked the noodles a few minutes too long.\n"
        "\n"
        "When everyone sat down, my younger brother said the pasta was soft, and my mother agreed"
        " politely. My father tasted the sauce and said it was good, which made me feel better. "
        "After dinner, he showed me how much salt to add and how to test the pasta before "
        "draining it. I made the same meal again the next week, and it turned out much better.",
    ),
    (
        "Write a brief character sketch of a middle school librarian.",
        "Ms. Patel has been the librarian at Lincoln Middle School for eleven years. She is in "
        "her forties, wears glasses on a cord around her neck, and usually has a pencil tucked "
        "behind one ear. She arrives before the first bell to check in returned books and set out"
        " new titles on a small display table near the entrance.\n"
        "\n"
        "Students know her as patient and organized. She remembers what most of them like to read"
        " and often sets aside a book she thinks a particular student will enjoy. She is firm "
        "about keeping the room quiet during class periods, but at lunch she allows a chess club "
        "to meet at the back tables. In the afternoons, she helps teachers find materials for "
        "their lessons.",
    ),
    (
        "Write a short summary of a small company's office move over a weekend.",
        "Last weekend, the twelve employees of a small accounting firm moved from their old "
        "office on the second floor of a downtown building to a larger space across town. On "
        "Friday afternoon, staff packed their desks into labeled boxes, and the IT coordinator "
        "disconnected the computers and printers. A moving company arrived early Saturday morning"
        " and finished loading the truck by eleven.\n"
        "\n"
        "At the new office, the movers placed furniture according to a floor plan the office "
        "manager had prepared. Several boxes went to the wrong rooms, but these were sorted out "
        "by mid-afternoon. On Sunday, the IT coordinator set up the network and tested each "
        "workstation. When employees arrived on Monday, most things were in place, and the firm "
        "opened to clients on schedule.",
    ),
    # conversational
    (
        "Is it okay to leave my phone charging overnight every night?",
        "Yes, for most modern phones it's generally fine to charge overnight. Current smartphones"
        " use lithium-ion batteries and have built-in charging controllers that stop drawing full"
        " power once the battery reaches 100 percent. Many also include an optimized or adaptive "
        "charging feature that holds the battery at around 80 percent and finishes the last "
        "stretch shortly before you usually wake up, which helps reduce long-term wear.\n"
        "\n"
        "That said, a few habits can help the battery last longer. Use the charger that came with"
        " the phone or a reputable certified one, and avoid charging it under a pillow or blanket"
        " where heat can build up, since heat is the main thing that degrades batteries over "
        "time. If your phone has an optimized charging setting, it's worth turning on. Otherwise,"
        " overnight charging shouldn't cause any noticeable problems.",
    ),
    (
        "Write a short email to my team moving Thursday's project meeting to Friday morning.",
        "Hi everyone,\n"
        "\n"
        "I wanted to let you know that this week's project meeting is moving from Thursday "
        "afternoon to Friday morning at 10:00. A couple of people have a client call that "
        "overlaps with the original time, and shifting it by a day means we can have the whole "
        "team in the room. The meeting will still be in the second-floor conference room, and the"
        " video link will stay the same for anyone joining remotely.\n"
        "\n"
        "The agenda hasn't changed. We'll review progress on the current milestone, go over any "
        "open questions from last week, and confirm next steps before the end of the month. If "
        "Friday at 10:00 doesn't work for you, please let me know by Wednesday so we can work "
        "something out.\n"
        "\n"
        "Thanks,\n"
        "[Your name]",
    ),
    (
        "What's the difference between an air fryer and a convection toaster oven?",
        "Both appliances cook food by circulating hot air with a fan, so the basic idea is the "
        "same. An air fryer is usually a compact unit with a pull-out basket. Its small chamber "
        "and strong fan heat up quickly and make food crisp, which works well for things like "
        "fries, chicken wings, and reheated leftovers. However, the basket holds a limited "
        "amount, so cooking for more than two people often means working in batches.\n"
        "\n"
        "A convection toaster oven is larger and has a flat rack and tray, so it can handle "
        "toast, small casseroles, a sheet of cookies, or several pieces of chicken laid out flat."
        " It tends to take a little longer to crisp food than an air fryer. If you want one "
        "versatile countertop appliance, the toaster oven is usually the better fit.",
    ),
    (
        "Which note-taking app would you recommend for a college student who uses Windows and an iPhone?",
        "For that combination, I'd recommend Microsoft OneNote. It's free, it runs well on both "
        "Windows and iPhone, and your notes sync automatically through your Microsoft account, so"
        " anything you write on your laptop during class will be on your phone when you want to "
        "review it later. Many colleges also provide Microsoft 365 accounts to students, which "
        "gives you extra cloud storage at no cost.\n"
        "\n"
        "OneNote is also flexible about how you organize things. You can create a notebook for "
        "each course, add sections for lectures and assignments, and type, draw, or paste in "
        "images and slides wherever you like on the page. If you prefer something lighter for "
        "quick lists and reminders, Google Keep is a reasonable alternative, but OneNote is the "
        "better choice for regular coursework across these two devices.",
    ),
    (
        "Can you write a short news summary about the library reopening on Maple Street?",
        "The Maple Street branch of the Riverton Public Library reopened on Saturday after a six-"
        "month renovation, drawing a steady stream of visitors throughout the day. The project, "
        "funded through the city's capital improvement budget, replaced the building's heating "
        "and cooling system, added new lighting, and expanded the children's area into a former "
        "storage room. The branch also now has a small study room that can be reserved online.\n"
        "\n"
        "Branch manager Linda Moreno said the library checked out more than 400 items on its "
        "first day back. Regular hours have resumed, with the branch open from 9 a.m. to 7 p.m. "
        "on weekdays and 10 a.m. to 4 p.m. on Saturdays. Library officials said the weekly story "
        "time for preschoolers will return next Tuesday, and a series of free computer classes is"
        " scheduled to begin in January.",
    ),
)
